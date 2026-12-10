"""Classification models, training, tuning, evaluation curves, and inference utilities.

This module implements all classifiers for network attack classification,
including model registry, hyperparameter grids, training, randomized search tuning,
cross-validation, learning/validation curve generation, persistence, and single-sample
prediction.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_validate,
    learning_curve,
    validation_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment,misc]
    XGBOOST_AVAILABLE = False


AVAILABLE_MODELS: Dict[str, BaseEstimator] = {
    "logistic_regression": LogisticRegression(
        max_iter=100, tol=1e-2, solver="liblinear", random_state=42,
    ),
    "decision_tree": DecisionTreeClassifier(max_depth=15, random_state=42),
    "svm": SVC(
        probability=True, kernel="linear", max_iter=500,
        cache_size=500, random_state=42,
    ),
}

if XGBOOST_AVAILABLE and XGBClassifier is not None:
    AVAILABLE_MODELS["xgboost"] = XGBClassifier(
        random_state=42,
        eval_metric="mlogloss",
        use_label_encoder=False,
        n_jobs=1,
    )


PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"],
    },
    "decision_tree": {
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
    },
    "svm": {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear"],
    },
}

if XGBOOST_AVAILABLE:
    PARAM_GRIDS["xgboost"] = {
        "n_estimators": [20, 40],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5],
    }


def _build_estimator(
    model_name: str,
    params: Optional[Dict[str, Any]] = None,
    class_weights: Optional[Union[str, Dict[Any, float]]] = None,
    random_state: int = 42,
) -> BaseEstimator:
    """Instantiate a fresh classifier from AVAILABLE_MODELS with optional configuration."""
    if model_name not in AVAILABLE_MODELS:
        available = ", ".join(sorted(AVAILABLE_MODELS.keys()))
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")

    model = clone(AVAILABLE_MODELS[model_name])
    model_params = model.get_params()

    updates: Dict[str, Any] = {}
    if "random_state" in model_params:
        updates["random_state"] = random_state
    if "probability" in model_params:
        updates["probability"] = True
    if "n_jobs" in model_params:
        updates["n_jobs"] = 1

    if model_name == "stacking":
        for sub_key in ("lr__random_state", "dt__random_state", "rf__random_state", "final_estimator__random_state"):
            if sub_key in model_params:
                updates[sub_key] = random_state
        for sub_key in ("lr__n_jobs", "rf__n_jobs", "final_estimator__n_jobs"):
            if sub_key in model_params:
                updates[sub_key] = 1

    if class_weights is not None:
        if "class_weight" in model_params:
            updates["class_weight"] = class_weights
        elif model_name == "stacking":
            for sub_key in (
                "lr__class_weight",
                "dt__class_weight",
                "rf__class_weight",
                "final_estimator__class_weight",
            ):
                if sub_key in model_params:
                    updates[sub_key] = class_weights

    if updates:
        model.set_params(**updates)

    if params:
        model.set_params(**params)

    return model


def train_model(
    X_train: Any,
    y_train: Any,
    model_name: str,
    params: Optional[Dict[str, Any]] = None,
    class_weights: Optional[Union[str, Dict[Any, float]]] = None,
    random_state: int = 42,
) -> Tuple[BaseEstimator, float]:
    """Train a classifier on the provided training data.

    Args:
        X_train: Training feature matrix.
        y_train: Training target labels.
        model_name: Key in AVAILABLE_MODELS.
        params: Optional dictionary of estimator hyperparameters.
        class_weights: Optional class weights ('balanced' or dict) applied if supported.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (fitted_model, training_time_seconds).
    """
    model = _build_estimator(
        model_name=model_name,
        params=params,
        class_weights=class_weights,
        random_state=random_state,
    )

    X_fit, y_fit = X_train, y_train
    # Subsample for slow models to keep training under ~15 seconds
    _SLOW_MODELS = {"svm", "logistic_regression", "knn"}
    _MAX_ROWS = 2000
    if model_name in _SLOW_MODELS and hasattr(X_train, "__len__") and len(X_train) > _MAX_ROWS:
        rng = np.random.RandomState(random_state)
        sub_idx = rng.choice(len(X_train), size=_MAX_ROWS, replace=False)
        X_fit = X_train[sub_idx] if isinstance(X_train, np.ndarray) else X_train.iloc[sub_idx]
        y_fit = y_train[sub_idx] if isinstance(y_train, np.ndarray) else y_train.iloc[sub_idx]

    start_time = time.perf_counter()
    model.fit(X_fit, y_fit)
    training_time = time.perf_counter() - start_time

    return model, training_time


def tune_hyperparameters(
    X_train: Any,
    y_train: Any,
    model_name: str,
    cv: int = 3,
    scoring: str = "f1_macro",
    n_iter: int = 4,
    random_state: int = 42,
    class_weights: Optional[Union[str, Dict[Any, float]]] = None,
) -> Tuple[BaseEstimator, Dict[str, Any], Dict[str, Any]]:
    """Tune model hyperparameters using RandomizedSearchCV.

    Subsamples large training sets during the CV search so tuning completes
    quickly, then refits the best configuration on the training set.
    """
    estimator = _build_estimator(
        model_name=model_name,
        class_weights=class_weights,
        random_state=random_state,
    )
    param_distributions = PARAM_GRIDS.get(model_name, {})

    if not param_distributions:
        effective_n_iter = 1
    elif all(isinstance(v, (list, tuple, np.ndarray)) for v in param_distributions.values()):
        total_combinations = int(np.prod([len(v) for v in param_distributions.values()]))
        effective_n_iter = max(1, min(n_iter, total_combinations))
    else:
        effective_n_iter = n_iter

    # Cap search dataset size to keep tuning fast (under ~10s per model)
    X_search, y_search = X_train, y_train
    _MAX_TUNE_ROWS = 1500
    if hasattr(X_train, "__len__") and len(X_train) > _MAX_TUNE_ROWS:
        rng = np.random.RandomState(random_state)
        sub_idx = rng.choice(len(X_train), size=_MAX_TUNE_ROWS, replace=False)
        X_search = X_train[sub_idx] if isinstance(X_train, np.ndarray) else X_train.iloc[sub_idx]
        y_search = y_train[sub_idx] if isinstance(y_train, np.ndarray) else y_train.iloc[sub_idx]

    effective_cv = max(2, min(int(cv), 3))

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=effective_n_iter,
        cv=effective_cv,
        scoring=scoring,
        random_state=random_state,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_search, y_search)

    return search.best_estimator_, dict(search.best_params_), dict(search.cv_results_)


def cross_validate_model(
    X_train: Any,
    y_train: Any,
    model: BaseEstimator,
    cv: int = 5,
    scoring: Optional[Union[str, Sequence[str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Perform cross-validation with multiple scoring metrics.

    Args:
        X_train: Feature matrix.
        y_train: Target labels.
        model: Unfitted or fitted scikit-learn compatible estimator (cloned internally).
        cv: Number of cross-validation folds or splitter.
        scoring: Metrics to evaluate; defaults to accuracy, precision_macro,
            recall_macro, and f1_macro.

    Returns:
        Dictionary containing cross-validation scores and timings.
    """
    if scoring is None:
        scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

    cv_scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=True,
    )
    return dict(cv_scores)


def get_learning_curve_data(
    model: BaseEstimator,
    X: Any,
    y: Any,
    cv: int = 5,
    train_sizes: Optional[Sequence[float]] = None,
    scoring: str = "f1_macro",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute learning curve data for a classifier.

    Args:
        model: Classifier estimator.
        X: Feature matrix.
        y: Target labels.
        cv: Number of cross-validation folds.
        train_sizes: Relative or absolute numbers of training examples.
        scoring: Scoring metric name.

    Returns:
        Tuple of (train_sizes, train_scores, val_scores).
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 5)

    sizes, train_scores, val_scores = learning_curve(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        train_sizes=train_sizes,
        scoring=scoring,
        n_jobs=1,
    )
    return sizes, train_scores, val_scores


def get_validation_curve_data(
    model: BaseEstimator,
    X: Any,
    y: Any,
    param_name: str,
    param_range: Sequence[Any],
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Tuple[Sequence[Any], np.ndarray, np.ndarray]:
    """Compute validation curve data across a range of values for one hyperparameter.

    Args:
        model: Classifier estimator.
        X: Feature matrix.
        y: Target labels.
        param_name: Hyperparameter name to vary.
        param_range: Values of the hyperparameter to evaluate.
        cv: Number of cross-validation folds.
        scoring: Scoring metric name.

    Returns:
        Tuple of (param_range, train_scores, val_scores).
    """
    train_scores, val_scores = validation_curve(
        estimator=model,
        X=X,
        y=y,
        param_name=param_name,
        param_range=param_range,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
    )
    return param_range, train_scores, val_scores


def save_model(model: BaseEstimator, filepath: str) -> str:
    """Persist a trained model to disk using joblib."""
    abs_path = os.path.abspath(filepath)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    joblib.dump(model, abs_path)
    return filepath


def load_model(filepath: str) -> BaseEstimator:
    """Load a persisted model from disk using joblib."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    return joblib.load(filepath)


def predict_single(
    model: BaseEstimator,
    preprocessor: Optional[Any],
    label_encoder: Optional[Any],
    features_dict: Dict[str, Any],
) -> Tuple[Any, Dict[str, float]]:
    """Preprocess a single sample dictionary and predict its class and probabilities.

    Args:
        model: Trained classifier.
        preprocessor: Fitted transformer/pipeline (or None if input is already numeric).
        label_encoder: Fitted LabelEncoder (or None if model outputs final labels).
        features_dict: Mapping of feature names to feature values.

    Returns:
        Tuple of (predicted_class, probabilities_dict).
    """
    df = pd.DataFrame([features_dict])

    if preprocessor is not None:
        if hasattr(preprocessor, "feature_names_in_"):
            df = df.reindex(columns=list(preprocessor.feature_names_in_))
        X_processed = preprocessor.transform(df)
    else:
        if hasattr(model, "feature_names_in_"):
            X_processed = df.reindex(columns=list(model.feature_names_in_))
        else:
            X_processed = df.to_numpy()

    raw_prediction = model.predict(X_processed)
    if label_encoder is not None:
        predicted_class = label_encoder.inverse_transform(raw_prediction)[0]
    else:
        predicted_class = raw_prediction[0]

    if hasattr(predicted_class, "item"):
        predicted_class = predicted_class.item()

    if hasattr(model, "predict_proba"):
        proba_row = model.predict_proba(X_processed)[0]
        if hasattr(model, "classes_"):
            raw_classes: List[Any] = list(model.classes_)
            if label_encoder is not None:
                class_labels = list(label_encoder.inverse_transform(raw_classes))
            else:
                class_labels = raw_classes
        elif label_encoder is not None and hasattr(label_encoder, "classes_"):
            class_labels = list(label_encoder.classes_)
        else:
            class_labels = list(range(len(proba_row)))

        probabilities: Dict[str, float] = {
            str(lbl.item() if hasattr(lbl, "item") else lbl): float(prob)
            for lbl, prob in zip(class_labels, proba_row)
        }
    else:
        probabilities = {str(predicted_class): 1.0}

    return predicted_class, probabilities
