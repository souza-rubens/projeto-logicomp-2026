from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

CSV_PATH = Path("data/credit_risk_dataset.csv")
TARGET_COL = "loan_status"
MODEL_DIR = Path("artifacts")
BUNDLE_PATH = MODEL_DIR / "decision_tree_bundle.joblib"


def load_and_clean_data(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado em: {csv_path}")

    df = pd.read_csv(csv_path)

    # Remove qualquer linha que tenha valor ausente em algum atributo
    df = df.dropna().copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    encoded_df = df.copy()
    mappings: dict[str, dict[str, int]] = {}

    categorical_cols = encoded_df.select_dtypes(include=["object", "string", "category"]).columns
    for col in categorical_cols:
        unique_vals = sorted(encoded_df[col].astype(str).unique())
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
        encoded_df[col] = encoded_df[col].astype(str).map(mapping).astype(int)
        mappings[col] = mapping

    return encoded_df, mappings


def train_and_save_bundle(
    csv_path: Path = CSV_PATH,
    output_path: Path = BUNDLE_PATH,
    max_depth: int = 4,
    random_state: int = 42,
) -> dict:
    df = load_and_clean_data(csv_path)
    encoded_df, category_mappings = encode_categoricals(df)

    feature_cols = [c for c in encoded_df.columns if c != TARGET_COL]
    X = encoded_df[feature_cols]
    y = encoded_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    feature_min = {col: float(X[col].min()) for col in feature_cols}
    feature_max = {col: float(X[col].max()) for col in feature_cols}

    bundle = {
        "model": model,
        "feature_names": feature_cols,
        "category_mappings": category_mappings,
        "feature_min": feature_min,
        "feature_max": feature_max,
        "test_accuracy": float(acc),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return bundle

def compare_depths(
    depths: tuple[int, ...] = (4, 5),
    csv_path: Path = CSV_PATH,
    random_state: int = 42,
) -> None:
    df = load_and_clean_data(csv_path)
    encoded_df, _ = encode_categoricals(df)

    feature_cols = [c for c in encoded_df.columns if c != TARGET_COL]
    X = encoded_df[feature_cols]
    y = encoded_df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    for depth in depths:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=random_state)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        used_feats = [
            feature_cols[i]
            for i in sorted({int(idx) for idx in clf.tree_.feature if int(idx) >= 0})
        ]
        n_leaves = int(clf.tree_.n_leaves)
        acc = accuracy_score(y_test, y_pred)

        print(f"\n=== max_depth={depth} ===")
        print(f"Acurácia no teste: {acc:.4f} | Folhas: {n_leaves}")
        print(f"Atributos usados nos nós ({len(used_feats)}): {used_feats}")
        print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred))
        print(classification_report(y_test, y_pred, digits=4))

if __name__ == "__main__":
    trained_bundle = train_and_save_bundle()
    print(f"Bundle salvo em {BUNDLE_PATH} | Acurácia no teste: {trained_bundle['test_accuracy']:.4f}")
    #compare_depths()
