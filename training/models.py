from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(slots=True)
class ModelTrainingResult:
    model_name: str
    metrics: dict[str, float]
    model: Pipeline
    feature_columns: list[str]
    target_column: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, output_dir: str | Path) -> Path:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        model_path = output / "best_model.joblib"
        dump_artifact(
            model_path,
            {
                "model": self.model,
                "model_name": self.model_name,
                "feature_columns": self.feature_columns,
                "target_column": self.target_column,
                "metrics": self.metrics,
                "metadata": self.metadata,
            },
        )
        return model_path


def train_candidate_models(
    frame: pd.DataFrame,
    target_column: str = "attrition_90d",
    random_state: int = 42,
    use_optional_boosters: bool = True,
) -> ModelTrainingResult:
    feature_columns = _feature_columns(frame, target_column)
    X = frame[feature_columns]
    y = frame[target_column].astype(int)

    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=stratify,
    )

    candidates = _candidate_estimators(random_state, use_optional_boosters=use_optional_boosters)
    results: list[ModelTrainingResult] = []
    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor(X_train)),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_classifier(pipeline, X_test, y_test)
        results.append(
            ModelTrainingResult(
                model_name=name,
                metrics=metrics,
                model=pipeline,
                feature_columns=feature_columns,
                target_column=target_column,
                metadata={"candidate_count": len(candidates)},
            )
        )

    best = max(
        results,
        key=lambda result: (result.metrics.get("roc_auc", 0.0), result.metrics.get("f1", 0.0)),
    )
    return best


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def evaluate_classifier(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    predictions = model.predict(X_test)
    probability = _positive_class_probability(model, X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
    }
    if y_test.nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, probability))
    else:
        metrics["roc_auc"] = 0.5
    return {key: round(value, 6) for key, value in metrics.items()}


def _positive_class_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if probabilities.shape[1] == 1:
            return probabilities[:, 0]
        return probabilities[:, 1]
    return model.predict(X).astype(float)


def _candidate_estimators(random_state: int, use_optional_boosters: bool) -> dict[str, Any]:
    candidates: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
        ),
    }
    if use_optional_boosters:
        try:
            from xgboost import XGBClassifier  # type: ignore

            candidates["xgboost"] = XGBClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.07,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=random_state,
            )
        except Exception:
            pass
        try:
            from lightgbm import LGBMClassifier  # type: ignore

            candidates["lightgbm"] = LGBMClassifier(
                n_estimators=150,
                learning_rate=0.06,
                num_leaves=15,
                class_weight="balanced",
                random_state=random_state,
                verbose=-1,
            )
        except Exception:
            pass
    return candidates


def _feature_columns(frame: pd.DataFrame, target_column: str) -> list[str]:
    excluded = {
        target_column,
        "client_id",
        "advisor_id",
        "client_since",
        "last_review_date",
        "last_campaign_response",
        "occupation",
    }
    return [column for column in frame.columns if column not in excluded]


def dump_artifact(path: str | Path, payload: dict[str, Any]) -> None:
    try:
        import joblib  # type: ignore

        joblib.dump(payload, path)
    except Exception:
        import pickle

        with Path(path).open("wb") as handle:
            pickle.dump(payload, handle)
