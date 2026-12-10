import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = (
    "C:/Users/R O G/Desktop/2nd Year/MachineLearning/CW/"
    "cm2604-telco-churn/data/telco-customer-churn.csv"
)
FIG_DIR = (
    "C:/Users/R O G/Desktop/2nd Year/MachineLearning/CW/"
    "cm2604-telco-churn/outputs/figures"
)


def load_and_clean(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[
        df["tenure"] == 0, "TotalCharges"
    ].fillna(0.0)
    df = df.dropna(subset=["TotalCharges"]).copy()

    y = (df["Churn"].str.strip() == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                categorical_cols,
            ),
        ]
    )


def main() -> None:
    X, y = load_and_clean(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    tuned_models = {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", LogisticRegression(C=5.0, class_weight=None, max_iter=2000, random_state=42)),
        ]),
        "KNN": Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", KNeighborsClassifier(n_neighbors=41, p=2, weights="uniform")),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor(X_train)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=10,
                    min_samples_leaf=10,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]),
    }

    for pipe in tuned_models.values():
        pipe.fit(X_train, y_train)

    # 1. Combined ROC Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, pipe in tuned_models.items():
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance")
    ax.set_title("ROC Curves — Tuned Models (Test Set)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig5_roc_curves_tuned.png", dpi=300)
    plt.close()

    # 2. Combined Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, pipe in tuned_models.items():
        PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
    ax.set_title("Precision-Recall Curves — Tuned Models (Test Set)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig6_pr_curves_tuned.png", dpi=300)
    plt.close()

    # 3. Confusion Matrices Side-by-Side
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, pipe) in zip(axes, tuned_models.items()):
        ConfusionMatrixDisplay.from_estimator(
            pipe, X_test, y_test, display_labels=["No", "Yes"], cmap="Blues", ax=ax
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig7_confusion_matrices_tuned.png", dpi=300)
    plt.close()

    # 4. Permutation Importance on Tuned Random Forest (Test Set)
    rf_pipe = tuned_models["Random Forest"]
    perm = permutation_importance(
        rf_pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    imp_df = (
        pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .head(10)
    )
    print("\n=== Top 10 Features by Permutation Importance (Tuned Random Forest, ROC-AUC drop) ===")
    print(imp_df.to_string(index=False))


if __name__ == "__main__":
    main()