from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
from z3 import And, Implies, Int, Real, Solver

BUNDLE_PATH = Path("artifacts/decision_tree_bundle.joblib")


@dataclass
class Z3CreditModel:
    solver: Solver
    vars_by_name: dict[str, Any]
    loan_status: Any
    path_formulas: list[Any]
    human_rules: list[str]
    category_mappings: dict[str, dict[str, int]]
    feature_names: list[str]


def create_z3_variables(feature_names: list[str], category_mappings: dict[str, dict[str, int]]) -> dict[str, Any]:
    z3_vars: dict[str, Any] = {}
    for name in feature_names:
        if name in category_mappings:
            z3_vars[name] = Int(name)
        else:
            z3_vars[name] = Real(name)
    return z3_vars


def extract_tree_rules(
    model: Any,
    feature_names: list[str],
    z3_vars: dict[str, Any],
    loan_status_var: Any,
) -> tuple[list[Any], list[str]]:
    tree = model.tree_
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    value = tree.value

    path_formulas: list[Any] = []
    human_rules: list[str] = []

    def dfs(node_id: int, conditions: list[Any], cond_texts: list[str]) -> None:
        # Nó folha
        if children_left[node_id] == children_right[node_id]:
            class_counts = value[node_id][0]
            predicted_class = int(class_counts.argmax())

            antecedent = And(*conditions) if conditions else True
            implication = Implies(antecedent, loan_status_var == predicted_class)
            path_formulas.append(implication)

            antecedent_text = " E ".join(cond_texts) if cond_texts else "SEMPRE"
            human_rules.append(f"({antecedent_text}) -> loan_status == {predicted_class}")
            return

        feat_name = feature_names[feature[node_id]]
        thresh = float(threshold[node_id])
        var = z3_vars[feat_name]

        # Ramo esquerdo: feature <= threshold
        left_cond = var <= thresh
        dfs(
            children_left[node_id],
            conditions + [left_cond],
            cond_texts + [f"{feat_name} <= {thresh:.6g}"],
        )

        # Ramo direito: feature > threshold
        right_cond = var > thresh
        dfs(
            children_right[node_id],
            conditions + [right_cond],
            cond_texts + [f"{feat_name} > {thresh:.6g}"],
        )

    dfs(0, [], [])
    return path_formulas, human_rules


def add_domain_and_consistency_constraints(
    solver: Solver,
    z3_vars: dict[str, Any],
    loan_status_var: Any,
    category_mappings: dict[str, dict[str, int]],
    feature_min: dict[str, float],
    feature_max: dict[str, float],
) -> None:
    # Target binário: 0 (aprovado) ou 1 (negado)
    solver.add(And(loan_status_var >= 0, loan_status_var <= 1))

    for name, var in z3_vars.items():
        if name in category_mappings:
            valid_codes = sorted(category_mappings[name].values())
            solver.add(And(var >= min(valid_codes), var <= max(valid_codes)))
        else:
            min_val = float(feature_min.get(name, 0.0))
            max_val = float(feature_max.get(name, 1e12))
            lower_bound = max(0.0, min_val) if name in {
                "person_age",
                "person_income",
                "person_emp_length",
                "loan_amnt",
                "loan_int_rate",
                "loan_percent_income",
                "cb_person_cred_hist_length",
            } else min_val
            solver.add(And(var >= lower_bound, var <= max_val))

    # Relação entre valor do empréstimo, renda anual e comprometimento da renda
    if {"loan_amnt", "person_income", "loan_percent_income"}.issubset(z3_vars.keys()):
        loan_amnt = z3_vars["loan_amnt"]
        person_income = z3_vars["person_income"]
        loan_pct = z3_vars["loan_percent_income"]
        solver.add(Implies(person_income > 0, loan_amnt == loan_pct * person_income))


def build_z3_credit_model(bundle_path: Path = BUNDLE_PATH) -> Z3CreditModel:
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle não encontrado em {bundle_path}. Rode train_tree.py primeiro.")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_names: list[str] = bundle["feature_names"]
    category_mappings: dict[str, dict[str, int]] = bundle.get("category_mappings", {})
    feature_min: dict[str, float] = bundle.get("feature_min", {})
    feature_max: dict[str, float] = bundle.get("feature_max", {})

    z3_vars = create_z3_variables(feature_names, category_mappings)
    loan_status_var = Int("loan_status")

    path_formulas, human_rules = extract_tree_rules(model, feature_names, z3_vars, loan_status_var)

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

    return Z3CreditModel(
        solver=solver,
        vars_by_name=z3_vars,
        loan_status=loan_status_var,
        path_formulas=path_formulas,
        human_rules=human_rules,
        category_mappings=category_mappings,
        feature_names=feature_names,
    )


def main() -> None:
    z3_model = build_z3_credit_model()
    print(f"Total de caminhos/regras convertidos para Z3: {len(z3_model.path_formulas)}\n")
    for idx, rule in enumerate(z3_model.human_rules, start=1):
        print(f"R{idx:02d}: {rule}")
    print("\nStatus inicial do solver:", z3_model.solver.check())


if __name__ == "__main__":
    main()
