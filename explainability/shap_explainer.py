from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def explain_client(model: Any, client_features: pd.DataFrame) -> list[dict[str, float | str]]:
    """Return top local drivers using SHAP when available, otherwise coefficient/importances fallback."""
    try:
        import shap  # type: ignore

        transformed = model.named_steps["preprocess"].transform(client_features)
        estimator = model.named_steps["model"]
        explainer = shap.Explainer(estimator)
        values = explainer(transformed)
        shap_values = np.asarray(values.values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]
        feature_names = _feature_names(model, client_features)
        scores = shap_values[0]
        return _top_driver_payload(feature_names, scores)
    except Exception:
        return _fallback_local_drivers(model, client_features)


def global_feature_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series | None = None,
) -> list[dict[str, float | str]]:
    estimator = model.named_steps["model"]
    feature_names = _feature_names(model, X)
    if hasattr(estimator, "feature_importances_"):
        scores = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        scores = np.abs(np.asarray(estimator.coef_, dtype=float)).reshape(-1)
    elif y is not None:
        from sklearn.inspection import permutation_importance  # type: ignore

        result = permutation_importance(model, X, y, n_repeats=5, random_state=42)
        feature_names = X.columns.tolist()
        scores = np.maximum(result.importances_mean, 0)
    else:
        scores = np.zeros(len(feature_names), dtype=float)
    return _top_driver_payload(feature_names, scores, limit=15)


def _fallback_local_drivers(
    model: Any, client_features: pd.DataFrame
) -> list[dict[str, float | str]]:
    estimator = model.named_steps["model"]
    feature_names = _feature_names(model, client_features)
    if hasattr(estimator, "feature_importances_"):
        scores = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        scores = np.abs(np.asarray(estimator.coef_, dtype=float)).reshape(-1)
    else:
        scores = np.ones(len(feature_names), dtype=float)
    return _top_driver_payload(feature_names, scores)


def _feature_names(model: Any, X: pd.DataFrame) -> list[str]:
    preprocessor = model.named_steps["preprocess"]
    try:
        return preprocessor.get_feature_names_out().tolist()
    except Exception:
        return X.columns.tolist()


def _top_driver_payload(
    feature_names: list[str],
    scores: np.ndarray,
    limit: int = 5,
) -> list[dict[str, float | str]]:
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(feature_names):
        limit = min(limit, len(feature_names), len(scores))
        feature_names = feature_names[:limit]
        scores = scores[:limit]
    order = np.argsort(np.abs(scores))[::-1][:limit]
    total = np.sum(np.abs(scores[order])) or 1.0
    return [
        {
            "feature": _clean_feature_name(feature_names[index]),
            "importance": round(float(abs(scores[index]) / total), 6),
            "direction": "increases_risk" if scores[index] >= 0 else "decreases_risk",
        }
        for index in order
    ]


def _clean_feature_name(name: Any) -> str:
    text = str(name)
    return text.replace("numeric__", "").replace("categorical__", "")
