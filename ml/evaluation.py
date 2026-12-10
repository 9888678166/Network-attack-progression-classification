"""Model evaluation, ROC analysis, error analysis, and comparison utilities."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _resolve_model_labels(
    model: Any,
    y_test: Any,
    y_pred: Optional[np.ndarray] = None,
    label_encoder: Any = None,
) -> tuple[np.ndarray, list[Any], list[str]]:
    """Resolve ground-truth array, label values, and human-readable class names."""
    y_true = np.asarray(y_test)
    pred_arr = np.asarray(y_pred) if y_pred is not None else None

    if label_encoder is not None and hasattr(label_encoder, "classes_"):
        encoded_classes = list(label_encoder.classes_)
        class_names = [str(c) for c in encoded_classes]

        true_in_classes = all(val in encoded_classes for val in np.unique(y_true))
        pred_is_int = pred_arr is not None and np.issubdtype(pred_arr.dtype, np.integer)

        if true_in_classes and pred_is_int and not all(
            isinstance(c, (int, np.integer)) for c in encoded_classes
        ):
            y_true = label_encoder.transform(y_true)
            labels: list[Any] = list(range(len(class_names)))
        elif true_in_classes and (pred_arr is None or all(val in encoded_classes for val in np.unique(pred_arr))):
            labels = encoded_classes
        else:
            labels = list(range(len(class_names)))

        return y_true, labels, class_names

    unique_values = set(np.unique(y_true).tolist())
    if pred_arr is not None:
        unique_values |= set(np.unique(pred_arr).tolist())

    if hasattr(model, "classes_"):
        model_classes = list(model.classes_)
        if unique_values.issubset(set(model_classes)):
            labels = model_classes
        else:
            labels = sorted(set(model_classes) | unique_values, key=str)
    else:
        labels = sorted(unique_values, key=lambda x: (str(type(x)), x))

    class_names = [str(label) for label in labels]
    return y_true, labels, class_names


def _resolve_prediction_labels(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[Any], list[str]]:
    """Resolve label values for y_true/y_pred alongside class_names."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    str_names = [str(c) for c in class_names]

    unique_vals = set(np.unique(y_true_arr).tolist()) | set(np.unique(y_pred_arr).tolist())
    if unique_vals.issubset(set(class_names)):
        labels: list[Any] = list(class_names)
    elif (
        np.issubdtype(y_true_arr.dtype, np.integer)
        and np.issubdtype(y_pred_arr.dtype, np.integer)
        and all(0 <= int(v) < len(str_names) for v in unique_vals)
    ):
        labels = list(range(len(str_names)))
    else:
        labels = list(range(len(str_names)))

    return y_true_arr, y_pred_arr, labels, str_names


def _align_score_columns(
    scores: np.ndarray,
    model: Any,
    labels: list[Any],
    label_encoder: Any = None,
) -> np.ndarray:
    """Align model score/probability columns to match the resolved labels order."""
    n_samples = scores.shape[0]
    n_labels = len(labels)

    if scores.ndim == 1:
        if n_labels == 2:
            return np.column_stack([-scores, scores])
        return scores.reshape(-1, 1)

    if not hasattr(model, "classes_"):
        return scores

    model_classes = list(model.classes_)
    if len(model_classes) == n_labels and model_classes == labels:
        return scores

    aligned = np.zeros((n_samples, n_labels), dtype=float)
    for col_idx, cls in enumerate(model_classes):
        if col_idx >= scores.shape[1]:
            break
        if cls in labels:
            target_idx = labels.index(cls)
            aligned[:, target_idx] = scores[:, col_idx]
        elif label_encoder is not None and hasattr(label_encoder, "classes_"):
            cls_str = str(cls)
            str_labels = [str(lbl) for lbl in labels]
            if cls_str in str_labels:
                aligned[:, str_labels.index(cls_str)] = scores[:, col_idx]

    return aligned


def _get_scores_and_probabilities(
    model: Any,
    X_test: Any,
    labels: list[Any],
    label_encoder: Any = None,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract predicted probabilities and/or decision scores when supported."""
    if hasattr(model, "predict_proba"):
        try:
            raw_proba = np.asarray(model.predict_proba(X_test), dtype=float)
            if raw_proba.ndim == 1 and len(labels) == 2:
                raw_proba = np.column_stack([1.0 - raw_proba, raw_proba])
            aligned_proba = _align_score_columns(raw_proba, model, labels, label_encoder)
            return aligned_proba, aligned_proba
        except (AttributeError, NotImplementedError):
            pass

    if hasattr(model, "decision_function"):
        try:
            raw_scores = np.asarray(model.decision_function(X_test), dtype=float)
            aligned_scores = _align_score_columns(raw_scores, model, labels, label_encoder)
            return None, aligned_scores
        except (AttributeError, NotImplementedError):
            pass

    return None, None


def _compute_roc_auc(
    y_true: np.ndarray,
    score_matrix: Optional[np.ndarray],
    labels: list[Any],
    is_probabilities: bool,
) -> Optional[float]:
    """Compute ROC-AUC for binary or multiclass (one-vs-rest) targets."""
    if score_matrix is None or len(labels) < 2:
        return None

    if len(labels) == 2:
        y_binary = (y_true == labels[1]).astype(int)
        if len(np.unique(y_binary)) < 2:
            return None
        return float(roc_auc_score(y_binary, score_matrix[:, 1]))

    if is_probabilities:
        try:
            return float(
                roc_auc_score(
                    y_true,
                    score_matrix,
                    multi_class="ovr",
                    average="macro",
                    labels=labels,
                )
            )
        except ValueError:
            pass

    per_class_aucs: list[float] = []
    for idx, cls in enumerate(labels):
        if idx >= score_matrix.shape[1]:
            continue
        y_binary = (y_true == cls).astype(int)
        if len(np.unique(y_binary)) < 2:
            continue
        per_class_aucs.append(float(roc_auc_score(y_binary, score_matrix[:, idx])))

    return float(np.mean(per_class_aucs)) if per_class_aucs else None


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    label_encoder: Any = None,
) -> dict[str, Any]:
    """Evaluate a trained classifier on test data and return comprehensive metrics."""
    start_time = time.perf_counter()
    y_pred = np.asarray(model.predict(X_test))
    inference_time = float(time.perf_counter() - start_time)

    y_true, labels, class_names = _resolve_model_labels(
        model=model,
        y_test=y_test,
        y_pred=y_pred,
        label_encoder=label_encoder,
    )

    y_proba, score_matrix = _get_scores_and_probabilities(
        model=model,
        X_test=X_test,
        labels=labels,
        label_encoder=label_encoder,
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_normalized = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    precisions = precision_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    recalls = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    supports = cm.sum(axis=1)

    per_class_metrics = [
        {
            "class_name": class_names[idx],
            "precision": float(precisions[idx]),
            "recall": float(recalls[idx]),
            "f1": float(f1s[idx]),
            "support": int(supports[idx]),
        }
        for idx in range(len(labels))
    ]

    roc_auc = _compute_roc_auc(
        y_true=y_true,
        score_matrix=score_matrix,
        labels=labels,
        is_probabilities=y_proba is not None,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(
                y_true, y_pred, labels=labels, average="weighted", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(
                y_true, y_pred, labels=labels, average="weighted", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_normalized.tolist(),
        "class_names": class_names,
        "roc_auc": roc_auc,
        "predictions": y_pred.tolist(),
        "probabilities": y_proba.tolist() if y_proba is not None else None,
        "inference_time": inference_time,
    }


def get_roc_curve_data(
    model: Any,
    X_test: Any,
    y_test: Any,
    label_encoder: Any = None,
) -> dict[str, dict[str, Any]]:
    """Compute one-vs-rest ROC curve coordinates and AUC for each class."""
    y_true, labels, class_names = _resolve_model_labels(
        model=model,
        y_test=y_test,
        y_pred=None,
        label_encoder=label_encoder,
    )

    _, score_matrix = _get_scores_and_probabilities(
        model=model,
        X_test=X_test,
        labels=labels,
        label_encoder=label_encoder,
    )
    if score_matrix is None:
        return {}

    roc_data: dict[str, dict[str, Any]] = {}
    for idx, cls in enumerate(labels):
        if idx >= score_matrix.shape[1]:
            continue
        y_binary = (y_true == cls).astype(int)
        if len(np.unique(y_binary)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_binary, score_matrix[:, idx])
        roc_data[class_names[idx]] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc(fpr, tpr)),
        }

    return roc_data


def get_error_analysis(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
) -> list[dict[str, Any]]:
    """Identify the most confused class pairs sorted by misclassification count."""
    y_true_arr, y_pred_arr, labels, str_names = _resolve_prediction_labels(
        y_true, y_pred, class_names
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    total_errors = int(cm.sum() - np.trace(cm))
    if total_errors == 0:
        return []

    confused_pairs: list[dict[str, Any]] = []
    n_classes = len(labels)
    for i in range(n_classes):
        for j in range(n_classes):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                confused_pairs.append(
                    {
                        "true_class": str_names[i],
                        "predicted_class": str_names[j],
                        "count": count,
                        "percentage": round(float(count / total_errors * 100.0), 4),
                    }
                )

    confused_pairs.sort(key=lambda item: item["count"], reverse=True)
    return confused_pairs


def compare_models(
    results_dict: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, Optional[str]]:
    """Build a model comparison DataFrame and return the best model by macro_f1."""
    columns = [
        "model",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "roc_auc",
        "training_time",
        "inference_time",
    ]
    if not results_dict:
        return pd.DataFrame(columns=columns), None

    rows: list[dict[str, Any]] = []
    for model_name, result in results_dict.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": result.get("accuracy"),
                "macro_f1": result.get("f1_macro", result.get("macro_f1")),
                "weighted_f1": result.get("f1_weighted", result.get("weighted_f1")),
                "roc_auc": result.get("roc_auc"),
                "training_time": result.get("training_time"),
                "inference_time": result.get("inference_time"),
            }
        )

    comparison_df = pd.DataFrame(rows, columns=columns)
    comparison_df = comparison_df.sort_values(
        by="macro_f1", ascending=False, na_position="last"
    ).reset_index(drop=True)

    valid_f1 = comparison_df.dropna(subset=["macro_f1"])
    best_model_name = (
        str(valid_f1.iloc[0]["model"]) if not valid_f1.empty else None
    )

    return comparison_df, best_model_name


def generate_classification_report_data(
    y_true: Any,
    y_pred: Any,
    class_names: list[str],
) -> dict[str, Any]:
    """Generate a structured classification report dictionary using scikit-learn."""
    y_true_arr, y_pred_arr, labels, str_names = _resolve_prediction_labels(
        y_true, y_pred, class_names
    )
    return classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=str_names,
        output_dict=True,
        zero_division=0,
    )
