"""Explainable AI utilities for trained network attack classifiers.

Provides global feature importance, permutation importance, SHAP explanations
and visualizations, LIME local explanations, and plain-language summaries for
network flow classification models.
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance

try:
    import shap
except ImportError:  # pragma: no cover - handled gracefully at runtime
    shap = None  # type: ignore[assignment]

try:
    import lime
    import lime.lime_tabular
except ImportError:  # pragma: no cover - handled gracefully at runtime
    lime = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

RANDOM_STATE = 42

_TREE_MODEL_HINTS = (
    "Tree",
    "Forest",
    "GradientBoosting",
    "HistGradientBoosting",
    "XGB",
    "LGBM",
    "CatBoost",
)

_DISCLAIMER = (
    "Disclaimer: These explanations reflect statistical model attributions "
    "and are not confirmed evidence of a network attack."
)


def _unwrap_estimator(model: Any) -> Any:
    """Return the final estimator when given a scikit-learn Pipeline."""
    if hasattr(model, "steps") and model.steps:
        return model.steps[-1][1]
    return model


def _is_tree_model(model: Any) -> bool:
    """Heuristically determine whether a model is supported by TreeExplainer."""
    est = _unwrap_estimator(model)
    cls_name = type(est).__name__
    if "AdaBoost" in cls_name or "Bagging" in cls_name:
        return False
    if hasattr(est, "tree_") or hasattr(est, "get_booster") or hasattr(est, "booster_"):
        return True
    return any(hint in cls_name for hint in _TREE_MODEL_HINTS)


def _to_numpy(data: Any) -> np.ndarray:
    """Convert array-like or DataFrame inputs into a NumPy array."""
    if hasattr(data, "to_numpy"):
        return data.to_numpy()
    return np.asarray(data)


def _subsample_data(data: Any, max_samples: int, random_state: int = RANDOM_STATE) -> Any:
    """Deterministically limit sample size to at most ``max_samples`` rows."""
    if max_samples <= 0:
        raise ValueError("max_samples must be a positive integer.")
    n_rows = len(data)
    if n_rows <= max_samples:
        return data
    rng = np.random.RandomState(random_state)
    indices = rng.choice(n_rows, size=max_samples, replace=False)
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    return np.asarray(data)[indices]


def _normalize_shap_values(shap_values: Any) -> Any:
    """Normalize SHAP output so multiclass values are a list of 2D arrays."""
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values
    if isinstance(shap_values, list):
        return [np.asarray(arr) for arr in shap_values]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # SHAP >= 0.45 often returns (n_samples, n_features, n_classes)
        return [arr[:, :, i] for i in range(arr.shape[2])]
    return arr


def _predict_proba_fn(model: Any):
    """Return a probability-like prediction callable for model-agnostic explainers."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba
    if hasattr(model, "decision_function"):
        def _decision_to_proba(X: Any) -> np.ndarray:
            scores = np.asarray(model.decision_function(X), dtype=float)
            if scores.ndim == 1:
                pos = 1.0 / (1.0 + np.exp(-np.clip(scores, -500.0, 500.0)))
                return np.column_stack([1.0 - pos, pos])
            shifted = scores - np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(shifted)
            return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        return _decision_to_proba

    def _hard_predict_proba(X: Any) -> np.ndarray:
        preds = np.asarray(model.predict(X))
        classes = getattr(model, "classes_", np.unique(preds))
        proba = np.zeros((len(preds), len(classes)), dtype=float)
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        for row_idx, pred in enumerate(preds):
            if pred in class_to_idx:
                proba[row_idx, class_to_idx[pred]] = 1.0
        return proba

    return _hard_predict_proba


def get_feature_importance(
    model: Any,
    feature_names: Sequence[str],
) -> list[tuple[str, float]]:
    """Extract sorted global feature importances from tree or linear models.

    Args:
        model: Trained classifier (or Pipeline) exposing ``feature_importances_``
            or ``coef_``.
        feature_names: Sequence of feature names matching the model inputs.

    Returns:
        List of ``(feature, importance)`` tuples sorted descending by importance.
    """
    names = [str(f) for f in feature_names]
    est = _unwrap_estimator(model)

    if hasattr(est, "feature_importances_"):
        raw = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float)
        raw = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        logger.warning(
            "Model %s exposes neither feature_importances_ nor coef_.",
            type(est).__name__,
        )
        return []

    raw = np.ravel(raw)
    if len(raw) != len(names):
        raise ValueError(
            f"Feature count mismatch: model has {len(raw)} importances, "
            f"got {len(names)} feature_names."
        )

    pairs = [(name, float(score)) for name, score in zip(names, raw)]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs


def get_permutation_importance(
    model: Any,
    X_test: Any,
    y_test: Any,
    feature_names: Sequence[str],
    n_repeats: int = 10,
) -> list[tuple[str, float, float]]:
    """Compute permutation importance on held-out test data.

    Args:
        model: Fitted scikit-learn compatible estimator.
        X_test: Test feature matrix.
        y_test: Ground-truth labels for ``X_test``.
        feature_names: Sequence of feature names corresponding to columns of ``X_test``.
        n_repeats: Number of permutation repeats per feature.

    Returns:
        List of ``(feature, mean_importance, std)`` tuples sorted descending by
        ``mean_importance``.
    """
    names = [str(f) for f in feature_names]
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )
    means = np.asarray(result.importances_mean, dtype=float)
    stds = np.asarray(result.importances_std, dtype=float)

    if len(means) != len(names):
        raise ValueError(
            f"Feature count mismatch: got {len(means)} importances for "
            f"{len(names)} feature_names."
        )

    rows = [
        (name, float(mean), float(std))
        for name, mean, std in zip(names, means, stds)
    ]
    rows.sort(key=lambda item: item[1], reverse=True)
    return rows


def get_shap_values(
    model: Any,
    X_sample: Any,
    feature_names: Sequence[str],
    max_samples: int = 100,
) -> tuple[Any, Any, list[str]] | None:
    """Compute SHAP values using TreeExplainer for tree models or KernelExplainer otherwise.

    Args:
        model: Trained classifier.
        X_sample: Input samples to explain; subsampled to ``max_samples`` rows.
        feature_names: Sequence of feature names.
        max_samples: Maximum number of rows from ``X_sample`` to evaluate.

    Returns:
        Tuple of ``(shap_values, expected_value, feature_names)`` where multiclass
        ``shap_values`` is normalized to a list of 2D arrays (one per class), or
        ``None`` if SHAP is unavailable or computation fails.
    """
    if shap is None:
        logger.error("SHAP computation failed: 'shap' package is not installed.")
        return None

    try:
        names = [str(f) for f in feature_names]
        sampled = _subsample_data(X_sample, max_samples=max_samples, random_state=RANDOM_STATE)
        X_arr = _to_numpy(sampled)

        est = _unwrap_estimator(model)
        explainer = None
        if _is_tree_model(est):
            try:
                explainer = shap.TreeExplainer(est)
                raw_shap = explainer.shap_values(X_arr)
            except Exception as tree_exc:
                logger.warning(
                    "TreeExplainer failed (%s); trying fallback.",
                    tree_exc,
                )
                explainer = None

        if explainer is None and hasattr(est, "coef_"):
            try:
                explainer = shap.LinearExplainer(est, X_arr[:30])
                raw_shap = explainer.shap_values(X_arr[:30])
            except Exception:
                explainer = None

        # Skip KernelExplainer entirely — it is O(n²) and hangs the UI
        # for non-tree / non-linear models.  Return None so the caller
        # can still show feature importance / permutation importance.
        if explainer is None:
            logger.warning(
                "SHAP skipped for %s: no fast explainer available.",
                type(est).__name__,
            )
            return None

        shap_values = _normalize_shap_values(raw_shap)
        expected_value = explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            expected_value = (
                float(expected_value.item())
                if expected_value.ndim == 0 or expected_value.size == 1
                else [float(v) for v in expected_value.ravel()]
            )
        elif isinstance(expected_value, (list, tuple)):
            expected_value = [float(v) for v in expected_value]
        else:
            expected_value = float(expected_value)

        return shap_values, expected_value, names
    except Exception as exc:
        logger.error("Failed to compute SHAP values: %s", exc, exc_info=True)
        return None


def get_shap_summary_plot(
    shap_values: Any,
    X_sample: Any,
    feature_names: Sequence[str],
    class_names: Sequence[str] | None = None,
) -> str | None:
    """Generate a SHAP summary plot encoded as a base64 PNG string.

    Args:
        shap_values: SHAP values array or list of per-class arrays.
        X_sample: Sample feature matrix matching ``shap_values``.
        feature_names: Sequence of feature names.
        class_names: Optional sequence of class labels for multiclass legends.

    Returns:
        Base64-encoded PNG image string, or ``None`` if plotting fails.
    """
    if shap_values is None:
        logger.error("Cannot generate SHAP summary plot: shap_values is None.")
        return None

    fig = None
    try:
        names = [str(f) for f in feature_names]
        cls_names = [str(c) for c in class_names] if class_names is not None else None
        X_arr = _to_numpy(X_sample)
        normalized = _normalize_shap_values(shap_values)

        if shap is not None:
            plt.figure(figsize=(10, 6))
            shap.summary_plot(
                normalized,
                X_arr,
                feature_names=names,
                class_names=cls_names,
                show=False,
            )
            fig = plt.gcf()
        else:
            # Fallback bar summary if shap is unavailable at plot time
            if isinstance(normalized, list):
                mean_abs = np.mean([np.mean(np.abs(arr), axis=0) for arr in normalized], axis=0)
            else:
                mean_abs = np.mean(np.abs(normalized), axis=0)
            order = np.argsort(mean_abs)
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh([names[i] for i in order], mean_abs[order], color="#1f77b4")
            ax.set_xlabel("mean(|SHAP value|)")
            ax.set_title("SHAP Feature Impact Summary")

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception as exc:
        logger.error("Failed to generate SHAP summary plot: %s", exc, exc_info=True)
        return None
    finally:
        if fig is not None:
            plt.close(fig)
        plt.close("all")


def get_shap_force_plot_data(
    shap_values: Any,
    expected_value: Any,
    instance_idx: int,
    feature_names: Sequence[str],
    class_names: Sequence[str] | None = None,
    X_sample: Any | None = None,
) -> dict[str, Any]:
    """Build structured force-plot contribution data for a single instance.

    Args:
        shap_values: SHAP values array, list of per-class arrays, or ``shap.Explanation``.
        expected_value: Base expected value (scalar or sequence for multiclass).
        instance_idx: Row index of the target instance.
        feature_names: Sequence of feature names.
        class_names: Optional sequence of class names for multiclass resolution.
        X_sample: Optional feature matrix to populate raw feature ``value`` fields.

    Returns:
        Dictionary containing ``base_value``, ``output_value``, ``predicted_class``,
        ``predicted_class_index``, and ``feature_contributions`` (a list of dicts
        with ``feature``, ``value``, and ``contribution``).
    """
    names = [str(f) for f in feature_names]

    instance_values: np.ndarray | None = None
    if X_sample is not None:
        instance_values = np.ravel(_to_numpy(X_sample)[instance_idx])
    elif (
        not isinstance(shap_values, np.ndarray)
        and hasattr(shap_values, "values")
        and hasattr(shap_values, "data")
        and shap_values.data is not None
    ):
        instance_values = np.ravel(np.asarray(shap_values.data)[instance_idx])

    normalized = _normalize_shap_values(shap_values)

    predicted_class_idx: int | None = None
    predicted_class_label: str | None = None

    if isinstance(normalized, list):
        num_classes = len(normalized)
        if num_classes == 0:
            raise ValueError("shap_values list is empty.")
        per_class_vectors = [np.ravel(np.asarray(arr[instance_idx], dtype=float)) for arr in normalized]

        if isinstance(expected_value, (list, tuple, np.ndarray)):
            ev_arr = np.ravel(np.asarray(expected_value, dtype=float))
            base_vals = [float(ev_arr[i]) if i < len(ev_arr) else float(ev_arr[0]) for i in range(num_classes)]
        else:
            base_vals = [float(expected_value)] * num_classes

        totals = [base_vals[i] + float(np.sum(per_class_vectors[i])) for i in range(num_classes)]
        predicted_class_idx = int(np.argmax(totals))
        base_value = base_vals[predicted_class_idx]
        contrib_vec = per_class_vectors[predicted_class_idx]
        if class_names is not None and predicted_class_idx < len(class_names):
            predicted_class_label = str(class_names[predicted_class_idx])
        else:
            predicted_class_label = str(predicted_class_idx)
    else:
        contrib_vec = np.ravel(np.asarray(normalized[instance_idx], dtype=float))
        if isinstance(expected_value, (list, tuple, np.ndarray)):
            ev_arr = np.ravel(np.asarray(expected_value, dtype=float))
            base_value = float(ev_arr[-1]) if len(ev_arr) > 0 else 0.0
        else:
            base_value = float(expected_value)

    if len(contrib_vec) != len(names):
        raise ValueError(
            f"Feature count mismatch: got {len(contrib_vec)} SHAP contributions "
            f"for {len(names)} feature_names."
        )

    contributions: list[dict[str, Any]] = []
    for idx, (feat, contrib) in enumerate(zip(names, contrib_vec)):
        raw_val: float | Any | None = None
        if instance_values is not None and idx < len(instance_values):
            val = instance_values[idx]
            raw_val = float(val) if isinstance(val, (int, float, np.number)) else val
        contributions.append(
            {
                "feature": feat,
                "value": raw_val,
                "contribution": float(contrib),
            }
        )

    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    return {
        "base_value": float(base_value),
        "output_value": float(base_value + float(np.sum(contrib_vec))),
        "predicted_class_index": predicted_class_idx,
        "predicted_class": predicted_class_label,
        "feature_contributions": contributions,
    }


def get_lime_explanation(
    model: Any,
    X_train: Any,
    instance: Any,
    feature_names: Sequence[str],
    class_names: Sequence[str] | None,
    num_features: int = 10,
) -> dict[str, Any] | None:
    """Explain a single prediction using LIME tabular explainer.

    Args:
        model: Trained classifier.
        X_train: Training data matrix used to fit the LIME discretizer/statistics.
        instance: Single feature vector (1D array-like or Series/single-row DataFrame).
        feature_names: Sequence of feature names.
        class_names: Sequence of class labels.
        num_features: Maximum number of top features to return.

    Returns:
        Dictionary with ``predicted_class``, ``prediction_probabilities``, and
        ``feature_weights`` (list of ``(feature, weight)`` tuples), or ``None`` if
        LIME is unavailable or explanation fails.
    """
    if lime is None:
        logger.error("LIME explanation failed: 'lime' package is not installed.")
        return None

    try:
        names = [str(f) for f in feature_names]
        X_train_arr = _to_numpy(X_train)
        instance_arr = np.ravel(_to_numpy(instance))

        predict_fn = _predict_proba_fn(model)
        probs = np.ravel(np.asarray(predict_fn(instance_arr.reshape(1, -1)), dtype=float))
        pred_idx = int(np.argmax(probs))

        if class_names is not None:
            resolved_classes = [str(c) for c in class_names]
        elif hasattr(model, "classes_"):
            resolved_classes = [str(c) for c in model.classes_]
        else:
            resolved_classes = [str(i) for i in range(len(probs))]

        predicted_class = (
            resolved_classes[pred_idx]
            if pred_idx < len(resolved_classes)
            else str(pred_idx)
        )

        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train_arr,
            feature_names=names,
            class_names=resolved_classes,
            mode="classification",
            random_state=RANDOM_STATE,
        )
        explanation = explainer.explain_instance(
            data_row=instance_arr,
            predict_fn=predict_fn,
            num_features=num_features,
            labels=(pred_idx,),
        )
        feature_weights = [
            (str(feat), float(weight))
            for feat, weight in explanation.as_list(label=pred_idx)
        ]

        prob_map = {
            (resolved_classes[i] if i < len(resolved_classes) else str(i)): float(p)
            for i, p in enumerate(probs)
        }

        return {
            "predicted_class": predicted_class,
            "prediction_probabilities": prob_map,
            "feature_weights": feature_weights,
        }
    except Exception as exc:
        logger.error("Failed to generate LIME explanation: %s", exc, exc_info=True)
        return None


def generate_plain_explanation(
    feature_contributions: Sequence[dict[str, Any] | tuple[str, float]],
    predicted_class: Any,
    class_names: Sequence[str] | None = None,
    top_n: int = 5,
) -> str:
    """Create a plain-language explanation from SHAP or LIME feature attributions.

    Args:
        feature_contributions: Sequence of contribution dicts
            (``{"feature": str, "value": Any, "contribution": float}``) or
            ``(feature, weight)`` tuples.
        predicted_class: Predicted class label or integer index.
        class_names: Optional sequence of class names to resolve integer indices.
        top_n: Maximum number of top contributing features to mention.

    Returns:
        Human-readable explanation string ending with an attribution disclaimer.
    """
    if isinstance(predicted_class, (int, np.integer)) and class_names is not None:
        idx = int(predicted_class)
        class_label = str(class_names[idx]) if 0 <= idx < len(class_names) else str(predicted_class)
    else:
        class_label = str(predicted_class)

    normalized_items: list[tuple[str, Any, float]] = []
    for item in feature_contributions:
        if isinstance(item, dict):
            feat = str(item.get("feature", "unknown"))
            val = item.get("value")
            score = float(item.get("contribution", item.get("weight", 0.0)))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            feat = str(item[0])
            val = None
            score = float(item[1])
        else:
            continue
        normalized_items.append((feat, val, score))

    normalized_items.sort(key=lambda entry: abs(entry[2]), reverse=True)
    top_items = [entry for entry in normalized_items[:top_n] if abs(entry[2]) > 0.0]

    if not top_items:
        return (
            f"This flow was classified as '{class_label}', though no individual "
            f"feature showed a strong attribution. {_DISCLAIMER}"
        )

    reasons: list[str] = []
    for feat, val, score in top_items:
        direction = "strongly supported this prediction" if score > 0 else "weighed against this prediction"
        if val is not None:
            val_text = f"{val:.4g}" if isinstance(val, (float, np.floating)) else str(val)
            reasons.append(f"{feat} (value={val_text}) {direction} ({score:+.2f})")
        else:
            reasons.append(f"{feat} {direction} ({score:+.2f})")

    reason_text = ", ".join(reasons)
    return (
        f"This flow was classified as '{class_label}' primarily because: "
        f"{reason_text}. {_DISCLAIMER}"
    )
