"""Class imbalance handling utilities for network attack classification.

Provides class distribution inspection, resampling/weighting strategies
(none, class_weight, SMOTE, random undersampling) with edge-case guards,
and comparative evaluation across strategies.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from collections import Counter
from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

logger = logging.getLogger(__name__)

DEFAULT_RANDOM_STATE = 42
SUPPORTED_STRATEGIES: tuple[str, ...] = (
    "none",
    "class_weight",
    "smote",
    "undersample",
)


def _to_python_scalar(value: Any) -> Any:
    """Convert NumPy scalar types to native Python primitives."""
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def _extract_1d_targets(y: Any) -> np.ndarray:
    """Validate and coerce target labels to a 1D NumPy array."""
    if y is None:
        raise ValueError("Target array `y` cannot be None.")

    y_arr = np.asarray(y)
    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
    elif y_arr.ndim != 1:
        raise ValueError(
            f"Target array `y` must be 1-dimensional, got shape {y_arr.shape}."
        )

    if y_arr.shape[0] == 0:
        raise ValueError("Target array `y` cannot be empty.")

    return y_arr


def _validate_xy(X: Any, y: Any) -> np.ndarray:
    """Validate feature/target alignment and return 1D target array."""
    if X is None:
        raise ValueError("Feature matrix `X` cannot be None.")

    y_arr = _extract_1d_targets(y)
    n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
    if n_samples != y_arr.shape[0]:
        raise ValueError(
            f"Mismatched sample counts: X has {n_samples} samples, y has {y_arr.shape[0]}."
        )
    return y_arr


def _count_classes(y_arr: np.ndarray) -> dict[Any, int]:
    """Count occurrences per class with native Python keys and int values."""
    try:
        classes, counts = np.unique(y_arr, return_counts=True)
        return {
            _to_python_scalar(cls): int(cnt) for cls, cnt in zip(classes, counts)
        }
    except TypeError:
        counter = Counter(_to_python_scalar(val) for val in y_arr)
        return {cls: int(cnt) for cls, cnt in counter.items()}


def get_class_distribution(y: Any) -> dict[str, Any]:
    """Compute class counts and imbalance ratio for a target array.

    Args:
        y: 1D array-like (or single-column 2D array) of class labels.

    Returns:
        Dictionary with:
            - ``counts``: Mapping of ``class_label -> count``.
            - ``imbalance_ratio``: Ratio ``max_count / min_count`` as a float
              (``1.0`` when only a single class is present or all classes match).
    """
    y_arr = _extract_1d_targets(y)
    counts = _count_classes(y_arr)
    count_values = list(counts.values())
    max_count = max(count_values)
    min_count = min(count_values)
    imbalance_ratio = float(max_count / min_count) if min_count > 0 else 1.0

    return {
        "counts": counts,
        "imbalance_ratio": imbalance_ratio,
    }


def apply_imbalance_strategy(
    X_train: Any,
    y_train: Any,
    strategy: str = "none",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Apply a class-imbalance handling strategy to training data.

    Args:
        X_train: Training feature matrix.
        y_train: Training target labels.
        strategy: One of ``'none'``, ``'class_weight'``, ``'smote'``,
            or ``'undersample'``.
        random_state: Random seed for reproducible resampling.

    Returns:
        Dictionary containing:
            - ``X_resampled``: Resulting feature matrix.
            - ``y_resampled``: Resulting target labels.
            - ``class_weights``: Mapping of ``class_label -> weight`` when
              ``strategy == 'class_weight'``, otherwise ``None``.
            - ``distribution_before``: Output of :func:`get_class_distribution`
              for ``y_train``.
            - ``distribution_after``: Output of :func:`get_class_distribution`
              for ``y_resampled``.
    """
    if not isinstance(strategy, str):
        raise ValueError(
            f"Strategy must be a string, got {type(strategy).__name__}."
        )
    strategy_norm = strategy.strip().lower()
    if strategy_norm not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Unsupported imbalance strategy {strategy!r}. "
            f"Expected one of {SUPPORTED_STRATEGIES}."
        )

    y_arr = _validate_xy(X_train, y_train)
    distribution_before = get_class_distribution(y_arr)
    counts = distribution_before["counts"]
    n_classes = len(counts)

    X_resampled = X_train
    y_resampled = y_train
    class_weights: dict[Any, float] | None = None

    if strategy_norm == "none":
        pass

    elif strategy_norm == "class_weight":
        classes = np.unique(y_arr)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_arr,
        )
        class_weights = {
            _to_python_scalar(cls): float(weight)
            for cls, weight in zip(classes, weights)
        }

    elif strategy_norm == "smote":
        if n_classes < 2:
            msg = (
                "SMOTE requires at least 2 classes, but only 1 class was found. "
                "Returning original training data unchanged."
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
        else:
            max_count = max(counts.values())
            minority_counts = [c for c in counts.values() if c < max_count]
            if not minority_counts:
                # Already perfectly balanced; SMOTE is a no-op.
                pass
            else:
                min_minority = min(minority_counts)
                if min_minority < 2:
                    msg = (
                        f"SMOTE requires at least 2 samples in every minority class "
                        f"(smallest class has {min_minority}). Returning original "
                        f"training data unchanged."
                    )
                    logger.warning(msg)
                    warnings.warn(msg, UserWarning, stacklevel=2)
                else:
                    k_neighbors = min(5, min_minority - 1)
                    if k_neighbors < 5:
                        msg = (
                            f"Smallest minority class has {min_minority} samples; "
                            f"reducing SMOTE k_neighbors from 5 to {k_neighbors}."
                        )
                        logger.warning(msg)
                        warnings.warn(msg, UserWarning, stacklevel=2)
                    sampler = SMOTE(
                        random_state=random_state,
                        k_neighbors=k_neighbors,
                    )
                    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

    elif strategy_norm == "undersample":
        if n_classes < 2:
            msg = (
                "RandomUnderSampler requires at least 2 classes, but only 1 class "
                "was found. Returning original training data unchanged."
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
        else:
            sampler = RandomUnderSampler(random_state=random_state)
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

    distribution_after = get_class_distribution(y_resampled)

    return {
        "X_resampled": X_resampled,
        "y_resampled": y_resampled,
        "class_weights": class_weights,
        "distribution_before": distribution_before,
        "distribution_after": distribution_after,
    }


def _accepts_param(fn: Any, param_name: str) -> bool:
    """Check whether a callable explicitly accepts ``param_name`` or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == param_name:
            return True
    return False


def _instantiate_model(
    model_class: Any,
    random_state: int,
    class_weights: dict[Any, float] | None,
) -> tuple[Any, bool]:
    """Build or clone a model instance, applying random_state and class_weight if supported.

    Returns:
        Tuple of ``(model_instance, used_class_weight)``.
    """
    used_class_weight = False

    if model_class is None:
        kwargs: dict[str, Any] = {
            "n_estimators": 20,
            "max_depth": 10,
            "n_jobs": 1,
            "random_state": random_state,
        }
        if class_weights is not None:
            kwargs["class_weight"] = class_weights
            used_class_weight = True
        return RandomForestClassifier(**kwargs), used_class_weight

    if not callable(model_class) and hasattr(model_class, "fit") and hasattr(model_class, "predict"):
        model = clone(model_class)
        params = model.get_params(deep=False)
        updates: dict[str, Any] = {}
        if "random_state" in params:
            updates["random_state"] = random_state
        if class_weights is not None and "class_weight" in params:
            updates["class_weight"] = class_weights
            used_class_weight = True
        if updates:
            model.set_params(**updates)
        return model, used_class_weight

    init_target = model_class.__init__ if inspect.isclass(model_class) else model_class
    kwargs = {}
    if _accepts_param(init_target, "random_state"):
        kwargs["random_state"] = random_state
    if class_weights is not None and _accepts_param(init_target, "class_weight"):
        kwargs["class_weight"] = class_weights
        used_class_weight = True

    return model_class(**kwargs), used_class_weight


def compare_imbalance_strategies(
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    model_class: Any = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Train and evaluate a classifier across all imbalance strategies.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features.
        y_val: Validation labels.
        model_class: Optional scikit-learn-compatible estimator class (or
            estimator instance to clone). Defaults to ``RandomForestClassifier``.
        random_state: Random seed for resampling and model training.

    Returns:
        Dictionary with:
            - ``comparison``: Mapping ``strategy -> metrics`` where each metrics
              dict contains ``macro_f1``, ``weighted_f1``, ``per_class_f1``,
              ``precision`` (macro), and ``recall`` (macro).
            - ``recommendation``: Strategy name with the highest ``macro_f1``.
    """
    _validate_xy(X_train, y_train)
    y_val_arr = _validate_xy(X_val, y_val)

    comparison: dict[str, dict[str, Any]] = {}

    for strategy in SUPPORTED_STRATEGIES:
        res = apply_imbalance_strategy(
            X_train,
            y_train,
            strategy=strategy,
            random_state=random_state,
        )
        X_res = res["X_resampled"]
        y_res = res["y_resampled"]
        class_weights = res["class_weights"]

        model, used_class_weight = _instantiate_model(
            model_class=model_class,
            random_state=random_state,
            class_weights=class_weights,
        )

        fit_kwargs: dict[str, Any] = {}
        if class_weights is not None and not used_class_weight:
            if _accepts_param(model.fit, "sample_weight"):
                fit_kwargs["sample_weight"] = compute_sample_weight(
                    class_weight="balanced",
                    y=np.asarray(y_res),
                )

        model.fit(X_res, y_res, **fit_kwargs)
        y_pred = model.predict(X_val)
        y_pred_arr = np.asarray(y_pred)

        labels = np.unique(np.concatenate([y_val_arr, y_pred_arr]))
        per_class_scores = f1_score(
            y_val_arr,
            y_pred_arr,
            labels=labels,
            average=None,
            zero_division=0,
        )
        per_class_f1 = {
            _to_python_scalar(lbl): float(score)
            for lbl, score in zip(labels, per_class_scores)
        }

        comparison[strategy] = {
            "macro_f1": float(
                f1_score(y_val_arr, y_pred_arr, average="macro", zero_division=0)
            ),
            "weighted_f1": float(
                f1_score(y_val_arr, y_pred_arr, average="weighted", zero_division=0)
            ),
            "per_class_f1": per_class_f1,
            "precision": float(
                precision_score(
                    y_val_arr, y_pred_arr, average="macro", zero_division=0
                )
            ),
            "recall": float(
                recall_score(y_val_arr, y_pred_arr, average="macro", zero_division=0)
            ),
        }

    # Prefer higher macro_f1, then weighted_f1, then earlier SUPPORTED_STRATEGIES order.
    recommendation = max(
        SUPPORTED_STRATEGIES,
        key=lambda s: (
            comparison[s]["macro_f1"],
            comparison[s]["weighted_f1"],
            -SUPPORTED_STRATEGIES.index(s),
        ),
    )

    return {
        "comparison": comparison,
        "recommendation": recommendation,
    }
