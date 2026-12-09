from __future__ import annotations

from typing import Any

import joblib
from z3 import Int, Optimize, Solver, sat

from tree_to_z3 import (
    BUNDLE_PATH,
    add_domain_and_consistency_constraints,
    create_z3_variables,
    extract_tree_rules,
)

FEATURE_LABELS_PT: dict[str, str] = {
    "person_age": "Idade (anos)",
    "person_income": "Renda anual",
    "person_home_ownership": "Situação de moradia (ex.: aluguel, própria, hipoteca)",
    "person_emp_length": "Tempo de emprego (anos)",
    "loan_intent": "Finalidade do empréstimo (ex.: educação, pessoal, médico)",
    "loan_grade": "Nota/classificação do empréstimo no cadastro (A a G, se disponível)",
    "loan_amnt": "Valor solicitado do empréstimo",
    "loan_int_rate": "Taxa de juros do empréstimo",
    "loan_percent_income": "Percentual da renda comprometida pelo empréstimo",
    "cb_person_default_on_file": "Histórico de inadimplência no cadastro",
    "cb_person_cred_hist_length": "Tempo de histórico de crédito (anos)",
}

CORE_COMPLETENESS_FEATURES: tuple[str, ...] = (
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "cb_person_default_on_file",
)


def _get_missing_relevant_features(
    bundle: dict[str, Any],
    known_inputs: dict[str, Any],
    include_core_fallback: bool = False,
) -> tuple[list[str], list[str]]:
    feature_names: list[str] = bundle["feature_names"]
    used_indices = {
        int(idx) for idx in bundle["model"].tree_.feature if int(idx) >= 0
    }
    relevant_features = [
        name for i, name in enumerate(feature_names) if i in used_indices
    ]
    if include_core_fallback:
        for feat in CORE_COMPLETENESS_FEATURES:
            if feat in feature_names and feat not in relevant_features:
                relevant_features.append(feat)

    has_income = known_inputs.get("person_income") is not None
    can_derive_pct = (
        known_inputs.get("loan_amnt") is not None
        and has_income
        and float(known_inputs["person_income"]) > 0
    )

    # loan_grade permanece livre no domínio categórico do Z3 quando omitido,
    # sem ser cobrado ao usuário como dado faltante.
    missing = [
        f
        for f in relevant_features
        if f != "loan_grade"
        and (f not in known_inputs or known_inputs[f] is None)
        and not (f == "loan_percent_income" and (can_derive_pct or not has_income))
    ]
    missing_pt = [FEATURE_LABELS_PT.get(f, f) for f in missing]
    return missing, missing_pt


def validate_known_inputs(
    bundle: dict[str, Any], known_inputs: dict[str, Any]
) -> dict[str, Any]:
    feature_names: list[str] = bundle["feature_names"]
    category_mappings: dict[str, dict[str, int]] = bundle.get("category_mappings", {})
    feature_min: dict[str, float] = bundle.get("feature_min", {})
    feature_max: dict[str, float] = bundle.get("feature_max", {})

    violations: list[dict[str, str]] = []
    provided = {k: v for k, v in known_inputs.items() if v is not None}

    for key, val in provided.items():
        if key not in feature_names:
            violations.append({
                "constraint": f"unknown_feature:{key}",
                "message": f"O atributo '{key}' não faz parte do modelo.",
            })
            continue

        if key in category_mappings:
            valid_codes = sorted(category_mappings[key].values())
            if isinstance(val, bool) or not isinstance(val, int) or val not in valid_codes:
                violations.append({
                    "constraint": f"domain:{key}",
                    "message": (
                        f"Valor inválido para '{key}' ({val}). "
                        f"Códigos permitidos: {valid_codes} ({category_mappings[key]})."
                    ),
                })
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                violations.append({
                    "constraint": f"type:{key}",
                    "message": f"O atributo '{key}' deve ser numérico, mas recebeu '{val}'.",
                })
                continue

            num_val = float(val)
            min_bound = float(feature_min.get(key, num_val))
            max_bound = float(feature_max.get(key, num_val))
            if key in {
                "person_age",
                "person_income",
                "person_emp_length",
                "loan_amnt",
                "loan_int_rate",
                "loan_percent_income",
                "cb_person_cred_hist_length",
            }:
                min_bound = max(0.0, min_bound)

            if num_val < min_bound or num_val > max_bound:
                violations.append({
                    "constraint": f"domain:{key}",
                    "message": (
                        f"'{key}' com valor {num_val} está fora do domínio permitido "
                        f"[{min_bound}, {max_bound}]."
                    ),
                })

    has_amnt = "loan_amnt" in provided
    has_inc = "person_income" in provided
    has_pct = "loan_percent_income" in provided

    if has_amnt and has_inc:
        amnt = float(provided["loan_amnt"])
        inc = float(provided["person_income"])
        if inc <= 0 and amnt > 0:
            violations.append({
                "constraint": "consistency:loan_amnt_vs_zero_income",
                "message": (
                    f"Inconsistência: 'loan_amnt' ({amnt}) é positivo com "
                    f"'person_income' ({inc}) não positivo."
                ),
            })
        elif inc > 0 and has_pct:
            pct = float(provided["loan_percent_income"])
            expected_pct = amnt / inc
            if abs(expected_pct - pct) > 0.01:
                violations.append({
                    "constraint": "consistency:loan_percent_income",
                    "message": (
                        f"Inconsistência: loan_amnt ({amnt}) / person_income ({inc}) = "
                        f"{expected_pct:.4f}, mas foi informado loan_percent_income = {pct}."
                    ),
                })

    return {
        "valid": len(violations) == 0,
        "violations": violations,
    }


def _new_base_solver(bundle: dict[str, Any]) -> tuple[Solver, dict[str, Any], Any]:
    feature_names = bundle["feature_names"]
    category_mappings = bundle.get("category_mappings", {})
    feature_min = bundle.get("feature_min", {})
    feature_max = bundle.get("feature_max", {})

    z3_vars = create_z3_variables(feature_names, category_mappings)
    loan_status_var = Int("loan_status")
    path_formulas, _ = extract_tree_rules(bundle["model"], feature_names, z3_vars, loan_status_var)

    solver = Solver()
    add_domain_and_consistency_constraints(
        solver=solver,
        z3_vars=z3_vars,
        loan_status_var=loan_status_var,
        category_mappings=category_mappings,
        feature_min=feature_min,
        feature_max=feature_max,
    )
    solver.add(*path_formulas)
    return solver, z3_vars, loan_status_var


def _add_known_inputs(solver: Solver, z3_vars: dict[str, Any], known_inputs: dict[str, Any]) -> None:
    for key, val in known_inputs.items():
        if val is None or key not in z3_vars:
            continue
        solver.add(z3_vars[key] == val)


def check_completeness_and_decision(
    bundle: dict[str, Any],
    known_inputs: dict[str, Any],
    require_income_for_decision: bool = False,
) -> dict[str, Any]:
    validation = validate_known_inputs(bundle, known_inputs)
    if not validation["valid"]:
        return {
            "status": "invalid_or_inconsistent",
            "valid": False,
            "violations": validation["violations"],
        }

    s0, vars0, status0 = _new_base_solver(bundle)
    _add_known_inputs(s0, vars0, known_inputs)
    s0.add(status0 == 0)
    can_approve = s0.check() == sat

    s1, vars1, status1 = _new_base_solver(bundle)
    _add_known_inputs(s1, vars1, known_inputs)
    s1.add(status1 == 1)
    can_deny = s1.check() == sat

    if not can_approve and not can_deny:
        return {
            "status": "inconsistent_or_unsat",
            "valid": True,
            "message": "Nenhuma combinação válida satisfaz as restrições com esses dados.",
        }

    has_income = known_inputs.get("person_income") is not None
    has_pct = known_inputs.get("loan_percent_income") is not None
    missing_key_financials = require_income_for_decision and not (has_income or has_pct)

    if (can_approve and can_deny) or missing_key_financials:
        missing, missing_pt = _get_missing_relevant_features(
            bundle=bundle,
            known_inputs=known_inputs,
            include_core_fallback=missing_key_financials,
        )
        return {
            "status": "incomplete",
            "valid": True,
            "can_approve": can_approve,
            "can_deny": can_deny,
            "needs_more_info": True,
            "missing_candidates": missing,
            "missing_candidates_pt": missing_pt,
        }

    decision = 0 if can_approve else 1
    return {
        "status": "decided",
        "valid": True,
        "loan_status": decision,
        "approved": decision == 0,
    }


def find_counterfactual_to_approve(
    bundle: dict[str, Any], known_inputs: dict[str, Any]
) -> dict[str, Any]:
    validation = validate_known_inputs(bundle, known_inputs)
    if not validation["valid"]:
        return {
            "found": False,
            "reason": "Entrada inválida ou inconsistente.",
            "violations": validation["violations"],
        }

    solver, z3_vars, loan_status_var = _new_base_solver(bundle)
    _add_known_inputs(solver, z3_vars, known_inputs)
    solver.add(loan_status_var == 0)

    if solver.check() != sat:
        return {
            "found": False,
            "reason": (
                "Não há atribuição satisfatível para loan_status == 0 mantendo "
                "os valores fixados e as regras do modelo."
            ),
            "violations": [],
        }

    model = solver.model()
    suggested: dict[str, Any] = {}
    changed_from_input: dict[str, Any] = {}

    for name, var in z3_vars.items():
        val = model.eval(var, model_completion=True)
        if name in bundle.get("category_mappings", {}):
            code = val.as_long()
            inv_map = {v: k for k, v in bundle["category_mappings"][name].items()}
            entry = {"code": code, "label": inv_map.get(code, str(code))}
            suggested[name] = entry
            if name in known_inputs and known_inputs[name] is not None and known_inputs[name] != code:
                changed_from_input[name] = {
                    "from": known_inputs[name],
                    "to": entry,
                }
        else:
            val_str = str(val)
            suggested[name] = val_str
            if name in known_inputs and known_inputs[name] is not None:
                try:
                    num_model = float(val.as_decimal(6).rstrip("?"))
                    if abs(num_model - float(known_inputs[name])) > 1e-4:
                        changed_from_input[name] = {
                            "from": known_inputs[name],
                            "to": val_str,
                        }
                except Exception:
                    pass

    return {
        "found": True,
        "suggested_assignment": suggested,
        "changed_from_input": changed_from_input,
    }


def optimize_max_loan_amount(
    bundle: dict[str, Any], known_inputs: dict[str, Any]
) -> dict[str, Any]:
    validation = validate_known_inputs(bundle, known_inputs)
    if not validation["valid"]:
        return {
            "found": False,
            "reason": "Entrada inválida ou inconsistente.",
            "violations": validation["violations"],
        }

    feature_names = bundle["feature_names"]
    category_mappings = bundle.get("category_mappings", {})
    feature_min = bundle.get("feature_min", {})
    feature_max = bundle.get("feature_max", {})

    z3_vars = create_z3_variables(feature_names, category_mappings)
    loan_status_var = Int("loan_status")
    path_formulas, _ = extract_tree_rules(bundle["model"], feature_names, z3_vars, loan_status_var)

    opt = Optimize()
    add_domain_and_consistency_constraints(
        solver=opt,
        z3_vars=z3_vars,
        loan_status_var=loan_status_var,
        category_mappings=category_mappings,
        feature_min=feature_min,
        feature_max=feature_max,
    )
    opt.add(*path_formulas)
    _add_known_inputs(opt, z3_vars, known_inputs)
    opt.add(loan_status_var == 0)

    loan_amnt_var = z3_vars["loan_amnt"]
    handle = opt.maximize(loan_amnt_var)

    if opt.check() != sat:
        return {
            "found": False,
            "reason": "Não é possível aprovar empréstimo com os dados informados.",
            "violations": [],
        }

    model = opt.model()
    max_val = model.eval(loan_amnt_var, model_completion=True)
    return {
        "found": True,
        "max_loan_amnt": str(max_val),
        "upper_bound_obj": str(opt.upper(handle)),
    }


def main() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    cat_maps = bundle.get("category_mappings", {})
    no_default_code = cat_maps.get("cb_person_default_on_file", {}).get("N", 0)

    print("Completude:", check_completeness_and_decision(bundle, {"person_age": 28, "loan_amnt": 12000}))
    print(
        "Otimização:",
        optimize_max_loan_amount(
            bundle,
            {"person_income": 75000, "cb_person_default_on_file": no_default_code},
        ),
    )


if __name__ == "__main__":
    main()
