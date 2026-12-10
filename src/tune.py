import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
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

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    refit_metric = "roc_auc"
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    experiments = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=42),
            {
                "model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [9, 15, 21, 31, 41],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [6, 10, 15, None],
                "model__min_samples_leaf": [1, 3, 5, 10],
                "model__max_features": ["sqrt", "log2", None],
                "model__class_weight": [None, "balanced"],
            },
        ),
    }

    best_estimators = {}

    for name, (estimator, param_grid) in experiments.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(X_train)),
            ("model", estimator),
        ])
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            refit=refit_metric,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_estimators[name] = search.best_estimator_

        print(f"\n=== {name} (Best {refit_metric}: {search.best_score_:.4f}) ===")
        print("Best params:", search.best_params_)

        y_pred = search.best_estimator_.predict(X_test)
        y_proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        print(
            f"Test | Acc: {accuracy_score(y_test, y_pred):.4f} | "
            f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f} | "
            f"F1: {f1_score(y_test, y_pred):.4f} | "
            f"Prec: {precision_score(y_test, y_pred):.4f} | "
            f"Rec: {recall_score(y_test, y_pred):.4f}"
        )

    print("\n=== Detailed Holdout Report (Best Tuned Models) ===")
    for name, model in best_estimators.items():
        y_pred = model.predict(X_test)
        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()