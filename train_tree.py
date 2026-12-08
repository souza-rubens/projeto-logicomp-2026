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


def main() -> None:
    df_clean = load_and_clean_data()
    df_encoded, category_mappings = encode_categoricals(df_clean)

    X = df_encoded.drop(columns=[TARGET_COL])
    y = df_encoded[TARGET_COL]

    # 80% treino / 20% teste conforme especificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Limite de profundidade para manter a conversão para o Z3 legível e tratável
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Registros após dropna: {len(df_clean)}")
    print(f"Acurácia no conjunto de teste: {accuracy:.4f}\n")
    print("Matriz de Confusão:")
    print(confusion_matrix(y_test, y_pred))
    print("\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=["Aprovado (0)", "Negado (1)"]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "feature_names": list(X.columns),
        "category_mappings": category_mappings,
        "feature_min": X.min().to_dict(),
        "feature_max": X.max().to_dict(),
    }
    joblib.dump(bundle, MODEL_DIR / "decision_tree_bundle.joblib")

    plt.figure(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=list(X.columns),
        class_names=["Aprovado (0)", "Negado (1)"],
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "decision_tree.png", dpi=150)
    plt.close()

    print(f"Artefatos salvos em '{MODEL_DIR}/'.")


if __name__ == "__main__":
    main()
