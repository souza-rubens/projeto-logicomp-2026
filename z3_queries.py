from typing import Any
from z3 import Int, Optimize, Solver, sat
from tree_to_z3 import (
    BUNDLE_PATH,
    add_domain_and_consistency_constraints,
    create_z3_variables,
    extract_tree_rules,
)
import joblib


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

    # Consistência entre loan_amnt, person_income e loan_percent_income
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
            # Tolerância de 0.01 para acomodar arredondamentos típicos do dataset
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
                # Comparação aproximada quando possível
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

def _print_section(title: str, payload: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    for k, v in payload.items():
        print(f"  {k}: {v}")


def main() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    cat_maps = bundle.get("category_mappings", {})

    rent_code = cat_maps.get("person_home_ownership", {}).get("RENT", 3)
    grade_d_code = cat_maps.get("loan_grade", {}).get("D", 3)
    no_default_code = cat_maps.get("cb_person_default_on_file", {}).get("N", 0)

    # 1. Teste de inconsistência explícita (loan_amnt / person_income != loan_percent_income)
    inconsistent_case = {
        "person_income": 60000,
        "loan_amnt": 30000,
        "loan_percent_income": 0.10,  # esperado ~0.50
    }
    _print_section(
        "1. Contrafactual com inconsistência explícita",
        find_counterfactual_to_approve(bundle, inconsistent_case),
    )

    # 2. Teste de violação de domínio (idade/renda fora do intervalo válido)
    out_of_domain_case = {
        "person_age": -5,
        "person_income": 50000,
    }
    _print_section(
        "2. Validação com violação de domínio",
        validate_known_inputs(bundle, out_of_domain_case),
    )

    # 3. Teste de contrafactual em um perfil tipicamente negado (ex.: regra R12)
    denied_profile = {
        "person_income": 25000,
        "loan_amnt": 15000,
        "loan_percent_income": 0.60,
        "person_home_ownership": rent_code,
        "loan_grade": grade_d_code,
        "cb_person_default_on_file": no_default_code,
    }
    cf_result = find_counterfactual_to_approve(bundle, denied_profile)
    _print_section("3. Contrafactual para aprovação (perfil negado)", cf_result)

    # 4. Teste de informação incompleta (se check_completeness_and_decision estiver no arquivo)
    if "check_completeness_and_decision" in globals():
        partial_case = {"person_age": 28, "loan_amnt": 12000}
        _print_section(
            "4. Verificação de completude (dados parciais)",
            check_completeness_and_decision(bundle, partial_case),
        )

    # 5. Teste de otimização de loan_amnt (se optimize_max_loan_amount estiver no arquivo)
    if "optimize_max_loan_amount" in globals():
        opt_case = {
            "person_income": 75000,
            "cb_person_default_on_file": no_default_code,
        }
        _print_section(
            "5. Otimização do valor máximo aprovado",
            optimize_max_loan_amount(bundle, opt_case),
        )


if __name__ == "__main__":
    main()
