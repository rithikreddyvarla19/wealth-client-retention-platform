from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from training.models import build_preprocessor


@dataclass(slots=True)
class HyperparameterSearchConfig:
    n_iter: int = 12
    cv: int = 3
    random_state: int = 42
    scoring: str = "roc_auc"


def optimize_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    config: HyperparameterSearchConfig | None = None,
) -> RandomizedSearchCV:
    config = config or HyperparameterSearchConfig()
    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X)),
            (
                "model",
                RandomForestClassifier(class_weight="balanced", random_state=config.random_state),
            ),
        ]
    )
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={
            "model__n_estimators": [100, 200, 400],
            "model__max_depth": [3, 5, 8, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None],
        },
        n_iter=config.n_iter,
        cv=config.cv,
        scoring=config.scoring,
        random_state=config.random_state,
        n_jobs=-1,
    )
    search.fit(X, y)
    return search
