"""Data validation, inspection, and preprocessing for network attack classification."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

RANDOM_SEED = 42

DEFAULT_ID_COLUMNS = {
    "flow id",
    "flow_id",
    "source ip",
    "source_ip",
    "src ip",
    "src_ip",
    "destination ip",
    "destination_ip",
    "dst ip",
    "dst_ip",
    "id",
}

INF_STRING_TOKENS = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


class InfToNaNTransformer(BaseEstimator, TransformerMixin):
    """Replace +/-inf values with NaN inside a scikit-learn numeric pipeline."""

    def fit(self, X: Any, y: Any = None) -> "InfToNaNTransformer":
        X_arr = np.asarray(X)
        self.n_features_in_ = X_arr.shape[1] if X_arr.ndim > 1 else 1
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64).copy()
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        X_arr[np.isinf(X_arr)] = np.nan
        return X_arr

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray(
            [f"x{i}" for i in range(getattr(self, "n_features_in_", 0))],
            dtype=object,
        )


class OutlierHandler(BaseEstimator, TransformerMixin):
    """Handle outliers in numerical arrays using train-fitted bounds.

    Parameters
    ----------
    method : {'clip', 'winsorize', 'none'}, default='clip'
        Outlier handling strategy.
        - 'clip': Clip values to [Q1 - iqr_factor * IQR, Q3 + iqr_factor * IQR].
        - 'winsorize': Clip values to train-fitted quantile bounds.
        - 'none': Return input unchanged.
    iqr_factor : float, default=1.5
        Multiplier for IQR when ``method='clip'``.
    winsorize_limits : tuple[float, float], default=(0.05, 0.05)
        Lower and upper tail proportions for ``method='winsorize'``.
    """

    def __init__(
        self,
        method: str = "clip",
        iqr_factor: float = 1.5,
        winsorize_limits: tuple[float, float] = (0.05, 0.05),
    ) -> None:
        self.method = method
        self.iqr_factor = iqr_factor
        self.winsorize_limits = winsorize_limits

    def fit(self, X: np.ndarray, y: Any = None) -> "OutlierHandler":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        n_features = X_arr.shape[1]
        self.n_features_in_ = n_features
        self.lower_bounds_ = np.full(n_features, -np.inf, dtype=np.float64)
        self.upper_bounds_ = np.full(n_features, np.inf, dtype=np.float64)

        method = (self.method or "none").lower()
        if method == "none" or X_arr.shape[0] == 0 or n_features == 0:
            return self

        if method == "clip":
            q1 = np.nanpercentile(X_arr, 25, axis=0)
            q3 = np.nanpercentile(X_arr, 75, axis=0)
            iqr = q3 - q1
            # Skip columns where IQR == 0 (e.g. sparse/binary flags) so they don't collapse to a constant.
            valid = np.isfinite(iqr) & (iqr > 0)
            self.lower_bounds_[valid] = q1[valid] - self.iqr_factor * iqr[valid]
            self.upper_bounds_[valid] = q3[valid] + self.iqr_factor * iqr[valid]
        elif method == "winsorize":
            low_p, high_p = self.winsorize_limits
            low_q = np.nanquantile(X_arr, low_p, axis=0)
            high_q = np.nanquantile(X_arr, 1.0 - high_p, axis=0)
            valid = np.isfinite(low_q) & np.isfinite(high_q) & (high_q > low_q)
            self.lower_bounds_[valid] = low_q[valid]
            self.upper_bounds_[valid] = high_q[valid]
        else:
            raise ValueError(
                f"Unsupported outlier method '{self.method}'. "
                "Choose from 'clip', 'winsorize', or 'none'."
            )

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64).copy()
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if (self.method or "none").lower() == "none" or X_arr.shape[1] == 0:
            return X_arr
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return np.asarray(
                [f"x{i}" for i in range(getattr(self, "n_features_in_", 0))],
                dtype=object,
            )
        return np.asarray(input_features, dtype=object)


class StringCategoricalFormatter(BaseEstimator, TransformerMixin):
    """Normalize categorical values to stripped strings while preserving NaNs."""

    def fit(self, X: Any, y: Any = None) -> "StringCategoricalFormatter":
        X_df = pd.DataFrame(X)
        self.n_features_in_ = X_df.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: Any) -> np.ndarray:
        X_df = pd.DataFrame(X).copy()
        for col in X_df.columns:
            series = X_df[col]
            mask = series.notna()
            formatted = np.full(len(series), np.nan, dtype=object)
            if mask.any():
                formatted[mask.to_numpy()] = series[mask].astype(str).str.strip().to_numpy()
            X_df[col] = formatted
        return X_df.to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray(
            [f"x{i}" for i in range(getattr(self, "n_features_in_", 0))],
            dtype=object,
        )


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove highly correlated features above ``threshold`` fitted on train data."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def fit(self, X: np.ndarray, y: Any = None) -> "CorrelationFilter":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        n_features = X_arr.shape[1]
        self.n_features_in_ = n_features
        self.support_mask_ = np.ones(n_features, dtype=bool)
        self.dropped_indices_: list[int] = []

        if n_features <= 1 or X_arr.shape[0] <= 1:
            return self

        corr_matrix = pd.DataFrame(X_arr).corr().abs().fillna(0.0).to_numpy()
        upper = np.triu(corr_matrix, k=1)

        to_drop = set()
        for j in range(n_features):
            if np.any(upper[:j, j] > self.threshold):
                # Only compare against columns that have not already been dropped.
                kept_preceding = [i for i in range(j) if i not in to_drop]
                if kept_preceding and np.any(upper[kept_preceding, j] > self.threshold):
                    to_drop.add(j)

        if len(to_drop) == n_features:
            to_drop.discard(0)

        for idx in sorted(to_drop):
            self.support_mask_[idx] = False
            self.dropped_indices_.append(idx)

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return X_arr[:, self.support_mask_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return np.where(self.support_mask_)[0]
        return self.support_mask_.copy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            input_features = np.asarray(
                [f"x{i}" for i in range(self.n_features_in_)], dtype=object
            )
        else:
            input_features = np.asarray(input_features, dtype=object)
        return input_features[self.support_mask_]


class AdaptiveSelectKBest(SelectKBest):
    """SelectKBest that safely clamps ``k`` to the available feature count."""

    def fit(self, X: np.ndarray, y: Any = None) -> "AdaptiveSelectKBest":
        n_features = X.shape[1]
        if self.k != "all" and isinstance(self.k, (int, np.integer)):
            if self.k > n_features:
                self.k = n_features
            elif self.k < 1:
                self.k = 1
        return super().fit(X, y)


class SafeSelectFromModel(SelectFromModel):
    """SelectFromModel that ensures at least one feature is retained."""

    def fit(self, X: np.ndarray, y: Any = None, **fit_params: Any) -> "SafeSelectFromModel":
        if self.max_features is not None and self.max_features > X.shape[1]:
            self.max_features = X.shape[1]
        super().fit(X, y, **fit_params)
        if not np.any(self._get_support_mask()) and X.shape[1] > 0:
            # Retain all features if estimator produced zero importances everywhere.
            self.threshold_ = -np.inf
        return self

    def _get_support_mask(self) -> np.ndarray:
        mask = super()._get_support_mask()
        if not np.any(mask) and len(mask) > 0:
            return np.ones_like(mask, dtype=bool)
        return mask


class AdaptivePCA(PCA):
    """PCA that safely clamps integer ``n_components`` to min(n_samples, n_features)."""

    def _clamp(self, X):
        max_allowed = min(X.shape[0], X.shape[1])
        if isinstance(self.n_components, (int, np.integer)) and self.n_components > max_allowed:
            self.n_components = max(1, max_allowed)

    def fit(self, X: np.ndarray, y: Any = None) -> "AdaptivePCA":
        self._clamp(X)
        return super().fit(X, y)

    def fit_transform(self, X: np.ndarray, y: Any = None) -> np.ndarray:
        self._clamp(X)
        return super().fit_transform(X, y)


def _to_json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars to JSON-serializable native Python types."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _coerce_numeric_strings(df: pd.DataFrame, skip_cols: set[str]) -> pd.DataFrame:
    """Convert object columns containing numeric strings and 'Infinity' tokens to float."""
    df_out = df.copy()
    for col in df_out.columns:
        if col in skip_cols:
            continue
        if pd.api.types.is_object_dtype(df_out[col]) or pd.api.types.is_string_dtype(df_out[col]):
            series = df_out[col]
            non_null = series.dropna()
            if non_null.empty:
                continue
            cleaned = non_null.astype(str).str.strip()
            lowered = cleaned.str.lower()
            cleaned = cleaned.where(~lowered.isin(INF_STRING_TOKENS), np.nan)
            cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "null": np.nan, "none": np.nan})

            # Only convert if non-empty tokens parse cleanly as numbers.
            valid_tokens = cleaned.dropna()
            if valid_tokens.empty:
                # All non-nulls were inf/nan tokens -> numeric column of NaNs.
                full_cleaned = series.astype(str).str.strip()
                full_lower = full_cleaned.str.lower()
                mask_inf = full_lower.isin(INF_STRING_TOKENS)
                numeric_series = pd.to_numeric(
                    series.where(~mask_inf, np.nan), errors="coerce"
                )
                df_out[col] = numeric_series
                continue

            parsed = pd.to_numeric(valid_tokens, errors="coerce")
            if parsed.notna().mean() >= 0.95:
                full_series = series.copy()
                is_inf_str = (
                    full_series.astype(str).str.strip().str.lower().isin(INF_STRING_TOKENS)
                )
                full_series = full_series.where(~is_inf_str, np.nan)
                df_out[col] = pd.to_numeric(full_series, errors="coerce")
    return df_out


def validate_upload(
    file: Union[str, Path, BinaryIO, Any],
) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """Validate an uploaded CSV or XLSX file and load it into a DataFrame.

    Supports file paths (``str`` / ``Path``), Flask ``FileStorage``, FastAPI
    ``UploadFile``, or standard Python file-like objects.

    Returns
    -------
    tuple[Optional[pd.DataFrame], Optional[str]]
        ``(df, None)`` if valid and readable, or ``(None, error_message)`` otherwise.
    """
    if file is None:
        return None, "No file provided."

    allowed_extensions = {".csv", ".xlsx"}

    if isinstance(file, (str, Path)):
        path = Path(file)
        if not path.exists() or not path.is_file():
            return None, f"File not found: {path}"
        ext = path.suffix.lower()
        if ext not in allowed_extensions:
            return None, f"Unsupported file type '{ext}'. Allowed types: .csv, .xlsx"
        source: Any = path
    else:
        filename = getattr(file, "filename", None) or getattr(file, "name", None)
        if not filename or not str(filename).strip():
            return None, "Uploaded file has no filename."
        ext = os.path.splitext(str(filename))[1].lower()
        if ext not in allowed_extensions:
            return None, f"Unsupported file type '{ext}'. Allowed types: .csv, .xlsx"
        # FastAPI UploadFile exposes underlying sync file via .file
        source = getattr(file, "file", file)
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass

    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(source, low_memory=False)
            except UnicodeDecodeError:
                if hasattr(source, "seek"):
                    source.seek(0)
                df = pd.read_csv(source, encoding="latin-1", low_memory=False)
        else:
            df = pd.read_excel(source, engine="openpyxl")
    except ImportError:
        return (
            None,
            "Excel (.xlsx) support requires 'openpyxl'. Please install openpyxl or upload a CSV file.",
        )
    except pd.errors.EmptyDataError:
        return None, "Uploaded file is empty."
    except pd.errors.ParserError as exc:
        return None, f"Failed to parse file: {exc}"
    except Exception as exc:
        return None, f"Could not read uploaded file: {exc}"

    if df is None or df.empty or df.shape[1] == 0:
        return None, "Uploaded dataset contains no rows or columns."

    return df, None


def get_dataset_info(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect a DataFrame and return structural, missing, inf, and statistical summaries."""
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if df.empty:
        return {
            "shape": (0, int(df.shape[1])),
            "rows": 0,
            "columns": int(df.shape[1]),
            "column_names": [str(c) for c in df.columns],
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "missing_counts": {str(col): 0 for col in df.columns},
            "inf_counts": {str(col): 0 for col in df.columns},
            "duplicates": 0,
            "numerical_cols": [],
            "categorical_cols": [],
            "stats_summary": {},
        }

    numerical_cols = df.select_dtypes(include=[np.number]).columns.astype(str).tolist()
    categorical_cols = [
        str(col) for col in df.columns if str(col) not in set(numerical_cols)
    ]

    missing_counts = {str(col): int(df[col].isna().sum()) for col in df.columns}

    inf_counts: dict[str, int] = {}
    for col in df.columns:
        col_str = str(col)
        if col_str in numerical_cols:
            vals = df[col].to_numpy(dtype=np.float64, copy=False)
            inf_counts[col_str] = int(np.isinf(vals).sum())
        else:
            inf_counts[col_str] = 0

    df_for_stats = df.replace([np.inf, -np.inf], np.nan) if any(inf_counts.values()) else df
    desc = df_for_stats.describe(include="all")
    stats_summary: dict[str, dict[str, Any]] = {}
    for col in desc.columns:
        col_stats = {}
        for stat_name, val in desc[col].items():
            col_stats[str(stat_name)] = _to_json_safe(val)
        stats_summary[str(col)] = col_stats

    return {
        "shape": (int(df.shape[0]), int(df.shape[1])),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": missing_counts,
        "inf_counts": inf_counts,
        "duplicates": int(df.duplicated().sum()),
        "numerical_cols": numerical_cols,
        "categorical_cols": categorical_cols,
        "stats_summary": stats_summary,
    }


def _safe_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float,
    val_size: float,
    test_size: float,
    timestamp_series: Optional[pd.Series],
    time_aware: bool,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, str, list[str]]:
    """Split dataset into train/val/test using time-aware ordering or stratified sampling."""
    warnings_list: list[str] = []
    n_samples = len(X)
    if n_samples < 3:
        raise ValueError(
            f"Dataset must have at least 3 rows for train/val/test split; got {n_samples}."
        )

    total_ratio = train_size + val_size + test_size
    if total_ratio <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    train_r = train_size / total_ratio
    val_r = val_size / total_ratio

    if time_aware and timestamp_series is not None:
        parsed_ts = pd.to_datetime(timestamp_series, errors="coerce")
        if parsed_ts.notna().sum() >= max(3, int(0.5 * n_samples)):
            order_idx = parsed_ts.sort_values(kind="mergesort", na_position="last").index
            X_sorted = X.loc[order_idx].reset_index(drop=True)
            y_sorted = y.loc[order_idx].reset_index(drop=True)

            train_end = max(1, min(n_samples - 2, int(round(n_samples * train_r))))
            val_end = max(
                train_end + 1,
                min(n_samples - 1, train_end + int(round(n_samples * val_r))),
            )

            return (
                X_sorted.iloc[:train_end].copy(),
                X_sorted.iloc[train_end:val_end].copy(),
                X_sorted.iloc[val_end:].copy(),
                y_sorted.iloc[:train_end].copy(),
                y_sorted.iloc[train_end:val_end].copy(),
                y_sorted.iloc[val_end:].copy(),
                "time_aware",
                warnings_list,
            )
        warnings_list.append(
            "Timestamp column could not be reliably parsed; falling back to stratified split."
        )

    # Stratified two-stage split: first train vs temp (val + test), then val vs test.
    val_plus_test_r = 1.0 - train_r
    test_within_temp_r = (test_size / total_ratio) / val_plus_temp if (val_plus_temp := val_plus_test_r) > 0 else 0.5

    class_counts = y.value_counts()
    can_stratify_first = len(class_counts) >= 2 and int(class_counts.min()) >= 2

    try:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=max(2, int(round(n_samples * val_plus_test_r)))
            if n_samples * val_plus_test_r < 2
            else val_plus_test_r,
            random_state=random_state,
            stratify=y if can_stratify_first else None,
        )
    except ValueError:
        warnings_list.append(
            "Stratified train split was not feasible due to rare classes; used random split."
        )
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=max(2, int(round(n_samples * val_plus_test_r)))
            if n_samples * val_plus_test_r < 2
            else val_plus_test_r,
            random_state=random_state,
            stratify=None,
        )
        can_stratify_first = False

    temp_counts = y_temp.value_counts()
    can_stratify_second = (
        can_stratify_first
        and len(temp_counts) >= 2
        and int(temp_counts.min()) >= 2
        and len(y_temp) >= 4
    )

    try:
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=test_within_temp_r,
            random_state=random_state,
            stratify=y_temp if can_stratify_second else None,
        )
    except ValueError:
        warnings_list.append(
            "Stratified val/test split was not feasible due to rare classes; used random val/test split."
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=test_within_temp_r,
            random_state=random_state,
            stratify=None,
        )

    split_mode = "stratified" if (can_stratify_first and can_stratify_second) else "random_fallback"
    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
        split_mode,
        warnings_list,
    )


def preprocess_dataset(
    df: pd.DataFrame,
    target_col: str,
    timestamp_col: Optional[str] = None,
    options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run full leak-free preprocessing for network attack classification.

    Parameters
    ----------
    df : pd.DataFrame
        Input raw dataset.
    target_col : str
        Name of the target classification column.
    timestamp_col : Optional[str], default=None
        Optional timestamp column used for time-aware splitting and excluded from features.
    options : Optional[dict], default=None
        Configuration dictionary supporting:
        - ``outlier_method``: 'clip' (default), 'winsorize', or 'none'
        - ``iqr_factor``: float (default 1.5)
        - ``winsorize_limits``: tuple[float, float] (default (0.05, 0.05))
        - ``variance_threshold``: float (default 0.0)
        - ``correlation_threshold``: float (default 0.95)
        - ``feature_selection_method``: 'mutual_info' (default), 'select_k_best',
          'tree', 'select_from_model', or 'none'
        - ``n_features`` / ``k_best`` / ``k``: int or 'all' (optional)
        - ``pca_components``: int, float, or None (default None)
        - ``train_size``: float (default 0.70)
        - ``val_size``: float (default 0.15)
        - ``test_size``: float (default 0.15)
        - ``time_aware_split``: bool (default True when timestamp_col is provided)
        - ``id_cols``: list[str] of extra ID columns to exclude
        - ``random_state``: int (default 42)

    Returns
    -------
    dict[str, Any]
        Dictionary containing processed splits, feature names, fitted LabelEncoder,
        fitted Pipeline (``preprocessor``), ``scaler``, ``pca``, and ``summary``.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input DataFrame is empty.")

    opts = dict(options or {})
    random_state = int(opts.get("random_state", RANDOM_SEED))
    outlier_method = str(opts.get("outlier_method", "clip")).lower()
    iqr_factor = float(opts.get("iqr_factor", 1.5))
    winsorize_limits = tuple(opts.get("winsorize_limits", (0.05, 0.05)))
    variance_threshold = float(opts.get("variance_threshold", 0.0))
    correlation_threshold = float(opts.get("correlation_threshold", 0.95))
    fs_method = str(
        opts.get("feature_selection_method", "mutual_info")
    ).lower()
    requested_k = (
        opts.get("n_features")
        if opts.get("n_features") is not None
        else opts.get("k_best", opts.get("k"))
    )
    pca_components = opts.get("pca_components", None)
    train_ratio = float(opts.get("train_size", 0.70))
    val_ratio = float(opts.get("val_size", 0.15))
    test_ratio = float(opts.get("test_size", 0.15))
    time_aware_split = bool(opts.get("time_aware_split", timestamp_col is not None))

    warnings_list: list[str] = []
    original_shape = (int(df.shape[0]), int(df.shape[1]))

    # Step 1: Copy DataFrame and strip whitespace from column names.
    work_df = df.copy()
    work_df.columns = work_df.columns.astype(str).str.strip()

    target_name = str(target_col).strip()
    if target_name not in work_df.columns:
        raise ValueError(
            f"Target column '{target_name}' not found in columns: {list(work_df.columns)}"
        )

    ts_name: Optional[str] = None
    if timestamp_col is not None and str(timestamp_col).strip():
        candidate_ts = str(timestamp_col).strip()
        if candidate_ts in work_df.columns and candidate_ts != target_name:
            ts_name = candidate_ts
        else:
            warnings_list.append(
                f"Timestamp column '{candidate_ts}' not found or equals target; ignoring."
            )

    # Drop rows with missing target labels.
    missing_target = work_df[target_name].isna().sum()
    if missing_target > 0:
        work_df = work_df.dropna(subset=[target_name])
        warnings_list.append(f"Dropped {int(missing_target)} rows with missing target values.")
    if work_df.empty:
        raise ValueError("No rows remaining after dropping missing target values.")

    if pd.api.types.is_object_dtype(work_df[target_name]) or pd.api.types.is_string_dtype(
        work_df[target_name]
    ):
        work_df[target_name] = work_df[target_name].astype(str).str.strip()

    # Step 2: Remove duplicate rows.
    rows_before_dedup = len(work_df)
    work_df = work_df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = int(rows_before_dedup - len(work_df))

    if len(work_df) < 3:
        raise ValueError(
            f"Only {len(work_df)} unique rows remain after deduplication; need at least 3."
        )

    # Step 4 (pre-identification): Identify excluded columns (target, timestamp, ID-like).
    extra_ids = {str(c).strip().lower() for c in opts.get("id_cols", [])}
    id_lookup = DEFAULT_ID_COLUMNS | extra_ids

    excluded_cols = {target_name}
    if ts_name is not None:
        excluded_cols.add(ts_name)

    id_cols_removed: list[str] = []
    for col in work_df.columns:
        if col in excluded_cols:
            continue
        col_norm = col.strip().lower().replace("-", " ")
        if col_norm in id_lookup or col_norm.replace(" ", "_") in id_lookup:
            id_cols_removed.append(col)
            excluded_cols.add(col)

    # Coerce numeric strings (including 'Infinity' tokens common in network flow logs).
    work_df = _coerce_numeric_strings(work_df, skip_cols=excluded_cols)

    # Step 3: Replace +/-inf with NaN across feature columns.
    feature_candidates = [col for col in work_df.columns if col not in excluded_cols]
    if not feature_candidates:
        raise ValueError(
            "No usable feature columns remain after excluding target, timestamp, and ID columns."
        )

    inf_values_replaced = 0
    for col in feature_candidates:
        if pd.api.types.is_numeric_dtype(work_df[col]):
            arr = work_df[col].to_numpy(dtype=np.float64, copy=False)
            n_inf = int(np.isinf(arr).sum())
            if n_inf > 0:
                inf_values_replaced += n_inf
                work_df[col] = work_df[col].replace([np.inf, -np.inf], np.nan)

    missing_handled = int(work_df[feature_candidates].isna().sum().sum())

    # Step 13: Split BEFORE fitting any stateful transformers (zero data leakage).
    X_raw = work_df[feature_candidates]
    y_raw = work_df[target_name]
    ts_series = work_df[ts_name] if ts_name is not None else None

    (
        X_train_df,
        X_val_df,
        X_test_df,
        y_train_s,
        y_val_s,
        y_test_s,
        split_method,
        split_warnings,
    ) = _safe_train_val_test_split(
        X=X_raw,
        y=y_raw,
        train_size=train_ratio,
        val_size=val_ratio,
        test_size=test_ratio,
        timestamp_series=ts_series,
        time_aware=time_aware_split,
        random_state=random_state,
    )
    warnings_list.extend(split_warnings)

    # Drop columns that are 100% NaN in X_train so SimpleImputer preserves column alignment.
    all_nan_cols = [col for col in feature_candidates if X_train_df[col].isna().all()]
    if all_nan_cols:
        X_train_df = X_train_df.drop(columns=all_nan_cols)
        X_val_df = X_val_df.drop(columns=all_nan_cols)
        X_test_df = X_test_df.drop(columns=all_nan_cols)
        warnings_list.append(
            f"Dropped {len(all_nan_cols)} all-NaN columns from training data: {all_nan_cols}"
        )

    usable_features = list(X_train_df.columns)
    if not usable_features:
        raise ValueError("All feature columns were empty/NaN in the training split.")

    # Encode target labels cleanly.
    label_encoder = LabelEncoder()
    all_classes_in_train = set(y_val_s.unique()).union(set(y_test_s.unique())).issubset(
        set(y_train_s.unique())
    )
    if all_classes_in_train:
        label_encoder.fit(y_train_s)
    else:
        label_encoder.fit(y_raw)
        warnings_list.append(
            "Validation/test split contains target labels absent from training split; "
            "LabelEncoder was fitted on full label set."
        )

    y_train_enc = label_encoder.transform(y_train_s)
    y_val_enc = label_encoder.transform(y_val_s)
    y_test_enc = label_encoder.transform(y_test_s)
    n_classes = len(label_encoder.classes_)

    # Step 4: Separate numerical and categorical features.
    numerical_cols = (
        X_train_df.select_dtypes(include=[np.number]).columns.astype(str).tolist()
    )
    categorical_cols = [
        col for col in usable_features if col not in set(numerical_cols)
    ]

    # Steps 5-8: Build ColumnTransformer with numerical & categorical sub-pipelines.
    transformers = []
    if numerical_cols:
        num_pipeline = Pipeline(
            steps=[
                ("inf_to_nan", InfToNaNTransformer()),
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "outlier_handler",
                    OutlierHandler(
                        method=outlier_method,
                        iqr_factor=iqr_factor,
                        winsorize_limits=winsorize_limits,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipeline, numerical_cols))

    if categorical_cols:
        cat_pipeline = Pipeline(
            steps=[
                ("formatter", StringCategoricalFormatter()),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_cols))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    # Steps 9-12: Assemble full Pipeline (fit on train only).
    pipeline_steps: list[tuple[str, Any]] = [
        ("column_transformer", column_transformer),
        ("variance_threshold", VarianceThreshold(threshold=variance_threshold)),
        ("correlation_filter", CorrelationFilter(threshold=correlation_threshold)),
    ]

    if n_classes < 2:
        warnings_list.append(
            "Only a single target class detected; supervised feature selection skipped."
        )
        effective_fs_method = "none"
    else:
        effective_fs_method = fs_method

    if effective_fs_method in {"mutual_info", "select_k_best", "selectkbest"}:
        if requested_k is None:
            # Default: retain up to 30 or 80% of encoded features if large, else keep all.
            k_val: Union[int, str] = "all"
        elif isinstance(requested_k, str) and requested_k.lower() == "all":
            k_val = "all"
        else:
            k_val = max(1, int(requested_k))

        def _fast_mutual_info(X_in, y_in, rs=random_state):
            if hasattr(X_in, "__len__") and len(X_in) > 1500:
                rng = np.random.RandomState(rs)
                sub = rng.choice(len(X_in), size=1500, replace=False)
                return mutual_info_classif(X_in[sub], y_in[sub], random_state=rs, n_neighbors=3)
            return mutual_info_classif(X_in, y_in, random_state=rs, n_neighbors=3)

        score_fn = _fast_mutual_info
        pipeline_steps.append(
            ("feature_selection", AdaptiveSelectKBest(score_func=score_fn, k=k_val))
        )
    elif effective_fs_method in {"tree", "select_from_model", "selectfrommodel"}:
        max_feats = None
        if requested_k is not None and not (
            isinstance(requested_k, str) and requested_k.lower() == "all"
        ):
            max_feats = max(1, int(requested_k))
        rf_estimator = RandomForestClassifier(
            n_estimators=30,
            max_depth=10,
            random_state=random_state,
            n_jobs=1,
        )
        pipeline_steps.append(
            (
                "feature_selection",
                SafeSelectFromModel(estimator=rf_estimator, max_features=max_feats),
            )
        )
    elif effective_fs_method == "none":
        pass
    else:
        raise ValueError(
            f"Unsupported feature_selection_method '{fs_method}'. "
            "Choose from 'mutual_info', 'select_k_best', 'tree', 'select_from_model', or 'none'."
        )

    if pca_components is not None:
        pipeline_steps.append(
            ("pca", AdaptivePCA(n_components=pca_components, random_state=random_state))
        )

    pipeline = Pipeline(steps=pipeline_steps)

    # Step 14: Fit pipeline strictly on training data, then transform all splits.
    X_train_proc = pipeline.fit_transform(X_train_df, y_train_enc)
    X_val_proc = pipeline.transform(X_val_df)
    X_test_proc = pipeline.transform(X_test_df)

    # Trace feature names and removal counts through each pipeline stage.
    ct_fitted = pipeline.named_steps["column_transformer"]
    ct_names = list(ct_fitted.get_feature_names_out())
    n_after_ct = len(ct_names)

    vt_fitted = pipeline.named_steps["variance_threshold"]
    vt_names = list(vt_fitted.get_feature_names_out(ct_names))
    n_after_vt = len(vt_names)

    cf_fitted = pipeline.named_steps["correlation_filter"]
    cf_names = list(cf_fitted.get_feature_names_out(vt_names))
    n_after_cf = len(cf_names)

    if "feature_selection" in pipeline.named_steps:
        fs_fitted = pipeline.named_steps["feature_selection"]
        fs_names = list(fs_fitted.get_feature_names_out(cf_names))
    else:
        fs_names = cf_names
    n_after_fs = len(fs_names)

    pca_fitted = pipeline.named_steps.get("pca")
    if pca_fitted is not None:
        final_feature_names = [f"pca_{i}" for i in range(X_train_proc.shape[1])]
    else:
        final_feature_names = [str(name) for name in fs_names]

    scaler_fitted = None
    if "num" in ct_fitted.named_transformers_:
        scaler_fitted = ct_fitted.named_transformers_["num"].named_steps["scaler"]

    low_variance_removed = n_after_ct - n_after_vt
    high_correlation_removed = n_after_vt - n_after_cf
    selection_removed = n_after_cf - n_after_fs
    total_features_removed = (
        len(id_cols_removed)
        + len(all_nan_cols)
        + low_variance_removed
        + high_correlation_removed
        + selection_removed
    )

    summary = {
        "original_shape": original_shape,
        "final_shape": (int(len(work_df)), int(X_train_proc.shape[1])),
        "missing_handled": missing_handled,
        "inf_values_replaced": inf_values_replaced,
        "duplicates_removed": duplicates_removed,
        "features_removed": int(total_features_removed),
        "features_removed_breakdown": {
            "id_columns": len(id_cols_removed),
            "all_nan_columns": len(all_nan_cols),
            "low_variance": int(low_variance_removed),
            "high_correlation": int(high_correlation_removed),
            "feature_selection": int(selection_removed),
        },
        "features_selected": int(X_train_proc.shape[1]),
        "scaling_method": "StandardScaler" if scaler_fitted is not None else "None",
        "outlier_method": outlier_method,
        "feature_selection_method": effective_fs_method,
        "pca_used": pca_fitted is not None,
        "pca_components": int(X_train_proc.shape[1]) if pca_fitted is not None else None,
        "split_method": split_method,
        "train_size": int(len(X_train_proc)),
        "val_size": int(len(X_val_proc)),
        "test_size": int(len(X_test_proc)),
        "numerical_features": numerical_cols,
        "categorical_features": categorical_cols,
        "id_columns_excluded": id_cols_removed,
        "classes": [str(c) for c in label_encoder.classes_],
        "n_classes": int(n_classes),
        "warnings": warnings_list,
    }

    return {
        "X_train": X_train_proc,
        "X_val": X_val_proc,
        "X_test": X_test_proc,
        "y_train": y_train_enc,
        "y_val": y_val_enc,
        "y_test": y_test_enc,
        "feature_names": final_feature_names,
        "label_encoder": label_encoder,
        "preprocessor": pipeline,
        "column_transformer": ct_fitted,
        "scaler": scaler_fitted,
        "pca": pca_fitted,
        "summary": summary,
    }
