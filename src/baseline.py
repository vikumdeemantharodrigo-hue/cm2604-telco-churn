import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = (
    "C:/Users/R O G/Desktop/2nd Year/MachineLearning/CW/"
    "cm2604-telco-churn/data/telco-customer-churn.csv"
)


def load_and_clean(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Blank TotalCharges rows correspond to new customers with tenure == 0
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

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    print("=== 5-Fold Stratified CV (Train Set) ===")
    for name, clf in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", clf),
        ])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        print(
            f"{name:20s} | "
            f"ROC-AUC: {scores['test_roc_auc'].mean():.4f} | "
            f"F1: {scores['test_f1'].mean():.4f} | "
            f"Prec: {scores['test_precision'].mean():.4f} | "
            f"Rec: {scores['test_recall'].mean():.4f}"
        )

    print("\n=== Holdout Test Set Baseline ===")
    for name, clf in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", clf),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        print(
            f"{name:20s} | "
            f"Acc: {accuracy_score(y_test, y_pred):.4f} | "
            f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f} | "
            f"F1: {f1_score(y_test, y_pred):.4f} | "
            f"Prec: {precision_score(y_test, y_pred):.4f} | "
            f"Rec: {recall_score(y_test, y_pred):.4f}"
        )


if __name__ == "__main__":
    main()