"""Leakage-safe baseline pipeline for the Indian Liver Patient dataset.

This project is educational research code, not a clinical diagnostic system.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

TARGET = "Dataset"
POSITIVE_LABEL = 1
RANDOM_STATE = 42
NUMERIC_FEATURES = [
    "Age",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Protiens",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
]
CATEGORICAL_FEATURES = ["Gender"]


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load data, validate the expected schema, and map Dataset=1 to positive."""
    frame = pd.read_csv(path)
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    frame = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]].copy()
    y_raw = pd.to_numeric(frame.pop(TARGET), errors="coerce")
    if y_raw.isna().any() or not set(y_raw.unique()).issubset({1, 2}):
        raise ValueError("Target column 'Dataset' must contain only labels 1 and 2.")
    y = (y_raw == POSITIVE_LABEL).astype("int8")
    return frame, y


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_models() -> dict[str, Pipeline]:
    """Return comparable models with preprocessing kept inside each pipeline."""
    estimators: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(
            kernel="rbf", probability=True, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    return {
        name: Pipeline(
            steps=[("preprocess", build_preprocessor()), ("model", estimator)]
        )
        for name, estimator in estimators.items()
    }


def evaluate_models(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.25
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cross-validate on training data, then evaluate once on a stratified holdout."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    for name, pipeline in build_models().items():
        cv_result = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=-1, error_score="raise"
        )
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = pipeline.predict(X_test)
        rows.append(
            {
                "model": name,
                **{
                    f"cv_{metric}_mean": float(cv_result[f"test_{metric}"].mean())
                    for metric in scoring
                },
                "holdout_accuracy": float(accuracy_score(y_test, predictions)),
                "holdout_balanced_accuracy": float(
                    balanced_accuracy_score(y_test, predictions)
                ),
                "holdout_precision": float(
                    precision_score(y_test, predictions, zero_division=0)
                ),
                "holdout_recall": float(
                    recall_score(y_test, predictions, zero_division=0)
                ),
                "holdout_f1": float(f1_score(y_test, predictions, zero_division=0)),
                "holdout_roc_auc": float(roc_auc_score(y_test, probabilities)),
            }
        )
        fitted_models[name] = pipeline

    results = pd.DataFrame(rows).sort_values(
        "cv_balanced_accuracy_mean", ascending=False
    ).reset_index(drop=True)
    best_name = str(results.loc[0, "model"])
    best_model = fitted_models[best_name]
    best_predictions = best_model.predict(X_test)
    best_probabilities = best_model.predict_proba(X_test)[:, 1]
    report = {
        "selected_model": best_name,
        "positive_class": "Dataset=1",
        "test_rows": int(len(y_test)),
        "confusion_matrix": confusion_matrix(y_test, best_predictions).tolist(),
        "classification_report": classification_report(
            y_test, best_predictions, target_names=["Dataset=2", "Dataset=1"],
            output_dict=True, zero_division=0
        ),
        "holdout_roc_auc": float(roc_auc_score(y_test, best_probabilities)),
        "class_distribution": {
            str(int(label)): int(count) for label, count in y.value_counts().sort_index().items()
        },
    }
    return results, {"report": report, "model": best_model}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("indian_liver_patient.csv"),
        help="Path to indian_liver_patient.csv"
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    X, y = load_dataset(args.data)
    results, best = evaluate_models(X, y)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "model_comparison.csv", index=False)
    (args.output / "evaluation.json").write_text(
        json.dumps(best["report"], indent=2), encoding="utf-8"
    )
    joblib.dump(best["model"], args.output / "best_model.joblib")
    print(results.to_string(index=False))
    print(f"\nSelected by mean CV balanced accuracy: {best['report']['selected_model']}")
    print(f"Artifacts written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
