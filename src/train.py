"""Train and compare baseline churn classifiers."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_data
from src.preprocessing import build_preprocessor

RANDOM_STATE = 42


def prepare_features(df: pd.DataFrame):
    """Clean common source quirks and separate features from target."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df["Churn"].map({"No": 0, "Yes": 1})
    X = df.drop(columns=["Churn", "customerID"], errors="ignore")
    return X, y


def main():
    df = load_data()
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = []
    Path("models").mkdir(exist_ok=True)
    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[("preprocess", build_preprocessor(X_train)), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "model": name,
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "average_precision": average_precision_score(y_test, probabilities),
        }
        results.append(metrics)
        print(f"\n{name}")
        print(pd.Series(metrics).to_string())
        print("\nConfusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(y_test, predictions))
        print("\nClassification report:")
        print(classification_report(y_test, predictions, target_names=["No churn", "Churn"]))
        joblib.dump(pipeline, Path("models") / f"{name}.joblib")

    print("\nModel comparison:")
    print(pd.DataFrame(results).set_index("model").round(3).to_string())


if __name__ == "__main__":
    main()
