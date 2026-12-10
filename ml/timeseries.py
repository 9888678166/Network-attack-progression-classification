"""Time series analysis and forecasting utilities for network attack progression."""

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

MIN_OBSERVATIONS = 10
DEFAULT_ARIMA_ORDERS = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (2, 1, 1),
    (0, 1, 1),
)
BENIGN_LABELS = frozenset(
    {"benign", "normal", "none", "legitimate", "0", "0.0", "false", "", "nan"}
)


class ForecastResult(tuple):
    """Forecast return container supporting both tuple unpacking and key access.

    Allows callers to unpack ``predicted, conf_int = forecast(...)`` as well as
    access ``fc['predicted']`` or ``fc['confidence_intervals']``.
    """

    _KEY_INDEX = {
        "predicted": 0,
        "predicted_values": 0,
        "forecast": 0,
        "confidence_intervals": 1,
        "conf_int": 1,
    }

    def __new__(
        cls, predicted: pd.Series, confidence_intervals: pd.DataFrame
    ) -> "ForecastResult":
        return super().__new__(cls, (predicted, confidence_intervals))

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            if key in self._KEY_INDEX:
                return super().__getitem__(self._KEY_INDEX[key])
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Return forecast component by key name, or default if missing."""
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def keys(self) -> Tuple[str, str]:
        """Return canonical mapping keys."""
        return ("predicted", "confidence_intervals")


def _prepare_numeric_series(
    series: Union[pd.Series, pd.DataFrame, Sequence[float], np.ndarray],
    min_obs: Optional[int] = MIN_OBSERVATIONS,
) -> pd.Series:
    """Coerce input to a finite numeric pandas Series and validate minimum length."""
    if isinstance(series, pd.DataFrame):
        if series.shape[1] != 1:
            raise ValueError(
                f"Expected a 1D series or single-column DataFrame, got shape {series.shape}."
            )
        s = series.iloc[:, 0]
    elif isinstance(series, pd.Series):
        s = series
    else:
        s = pd.Series(series)

    numeric = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    numeric = numeric.astype(float)

    if min_obs is not None and len(numeric) < min_obs:
        raise ValueError(
            f"Series must contain at least {min_obs} valid observations, got {len(numeric)}."
        )
    if numeric.empty:
        raise ValueError("Series contains no valid numeric observations.")
    return numeric


def _identify_attacks(target_series: pd.Series) -> pd.Series:
    """Return boolean Series indicating whether each row represents an attack."""
    if pd.api.types.is_bool_dtype(target_series):
        return target_series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(target_series):
        return target_series.notna() & (target_series.fillna(0) != 0)

    normalized = (
        target_series.astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
    )
    return target_series.notna() & (~normalized.isin(BENIGN_LABELS))


def _fit_arima_single(
    series: pd.Series,
    order: Tuple[int, int, int],
    enforce_constraints: bool = True,
) -> Tuple[Any, str]:
    """Fit a single ARIMA model and render summary while suppressing warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", ValueWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        model = ARIMA(
            series,
            order=order,
            enforce_stationarity=enforce_constraints,
            enforce_invertibility=enforce_constraints,
        )
        fit = model.fit()
        return fit, str(fit.summary())


def create_time_series(
    df: pd.DataFrame,
    target_col: str,
    timestamp_col: Optional[str] = None,
    window_minutes: int = 5,
) -> pd.DataFrame:
    """Aggregate network flow records into windowed attack progression time series.

    Parameters
    ----------
    df : pd.DataFrame
        Input network flow DataFrame.
    target_col : str
        Column containing attack/benign labels or binary attack indicators.
    timestamp_col : str or None, optional
        Timestamp column to parse and bin into windows. If None, sequential
        windows are synthesized from row order.
    window_minutes : int, default=5
        Window duration in minutes.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``time_window`` with columns:
        ``attack_count``, ``attack_fraction``, ``risk_score``, ``dominant_attack_type``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if window_minutes <= 0:
        raise ValueError("window_minutes must be a positive integer.")

    columns = ["attack_count", "attack_fraction", "risk_score", "dominant_attack_type"]
    if df.empty:
        empty_index = pd.DatetimeIndex([], name="time_window")
        return pd.DataFrame(columns=columns, index=empty_index)

    work_df = df[[target_col]].copy()
    work_df["_is_attack"] = _identify_attacks(work_df[target_col])

    if timestamp_col is not None:
        if timestamp_col not in df.columns:
            raise ValueError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")
        parsed_ts = pd.to_datetime(df[timestamp_col], errors="coerce")
        valid_mask = parsed_ts.notna()
        if not valid_mask.any():
            raise ValueError(
                f"Could not parse any valid timestamps from column '{timestamp_col}'."
            )
        work_df = work_df.loc[valid_mask].copy()
        work_df["_ts"] = parsed_ts.loc[valid_mask]
        work_df = work_df.sort_values("_ts", kind="mergesort")
        work_df["_time_window"] = work_df["_ts"].dt.floor(f"{int(window_minutes)}min")
    else:
        n_rows = len(work_df)
        rows_per_window = max(1, int(round(window_minutes)))
        if n_rows // rows_per_window < MIN_OBSERVATIONS:
            rows_per_window = max(1, n_rows // MIN_OBSERVATIONS)
        elif n_rows // rows_per_window > 500:
            rows_per_window = max(rows_per_window, int(np.ceil(n_rows / 500)))

        window_ids = np.arange(n_rows) // rows_per_window
        n_windows = int(window_ids.max()) + 1
        synthetic_index = pd.date_range(
            start=pd.Timestamp("2024-01-01 00:00:00"),
            periods=n_windows,
            freq=f"{int(window_minutes)}min",
        )
        work_df["_time_window"] = synthetic_index[window_ids]

    grouped = work_df.groupby("_time_window", sort=True)
    total_counts = grouped["_is_attack"].size().astype(int)
    attack_counts = grouped["_is_attack"].sum().astype(int)
    attack_fractions = (attack_counts / total_counts.replace(0, np.nan)).fillna(0.0)

    max_attacks = max(int(attack_counts.max()), 1)
    volume_ratio = attack_counts / max_attacks
    risk_scores = np.where(
        attack_counts > 0,
        np.clip(0.6 * attack_fractions + 0.4 * volume_ratio, 0.0, 1.0),
        0.0,
    )

    attack_rows = work_df.loc[work_df["_is_attack"]]
    if attack_rows.empty:
        dominant_types = pd.Series("none", index=attack_counts.index, dtype=object)
    else:
        dominant_per_window = (
            attack_rows.groupby("_time_window")[target_col]
            .agg(lambda s: str(s.mode().iloc[0]) if not s.mode().empty else "none")
        )
        dominant_types = dominant_per_window.reindex(attack_counts.index, fill_value="none")

    ts_df = pd.DataFrame(
        {
            "attack_count": attack_counts.astype(int),
            "attack_fraction": attack_fractions.astype(float),
            "risk_score": risk_scores.astype(float),
            "dominant_attack_type": dominant_types.astype(object),
        },
        index=attack_counts.index,
    )
    ts_df.index.name = "time_window"
    return ts_df


def compute_moving_averages(
    series: Union[pd.Series, pd.DataFrame, Sequence[float], np.ndarray],
    windows: Sequence[int] = (3, 5, 10),
) -> pd.DataFrame:
    """Compute simple moving averages across multiple window sizes.

    Uses ``min_periods=1`` so short series are handled without leading NaNs.
    """
    clean = _prepare_numeric_series(series, min_obs=1)
    if not windows:
        raise ValueError("windows must contain at least one positive integer.")

    col_name = str(getattr(series, "name", None) or "value")
    result = pd.DataFrame({col_name: clean}, index=clean.index)

    for w in windows:
        w_int = int(w)
        if w_int < 1:
            raise ValueError(f"Moving average window size must be >= 1, got {w}.")
        result[f"ma_{w_int}"] = clean.rolling(window=w_int, min_periods=1).mean()

    return result


def check_stationarity(
    series: Union[pd.Series, pd.DataFrame, Sequence[float], np.ndarray],
) -> Dict[str, Any]:
    """Run the Augmented Dickey-Fuller test and return stationarity diagnostics."""
    clean = _prepare_numeric_series(series, min_obs=MIN_OBSERVATIONS)
    values = clean.to_numpy(dtype=float)

    # adfuller raises ValueError on constant series; a constant signal is stationary.
    if np.ptp(values) == 0.0 or np.allclose(values, values[0]):
        return {
            "adf_statistic": 0.0,
            "p_value": 0.0,
            "is_stationary": True,
            "critical_values": {"1%": 0.0, "5%": 0.0, "10%": 0.0},
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            adf_result = adfuller(values, autolag="AIC")
        except ValueError:
            safe_maxlag = max(0, min(1, len(values) // 3 - 1))
            adf_result = adfuller(values, maxlag=safe_maxlag, autolag=None)

    adf_stat = float(adf_result[0])
    p_value = float(adf_result[1])
    critical_values = {str(k): float(v) for k, v in adf_result[4].items()}

    return {
        "adf_statistic": adf_stat,
        "p_value": p_value,
        "is_stationary": bool(p_value < 0.05),
        "critical_values": critical_values,
    }


def fit_arima(
    series: Union[pd.Series, pd.DataFrame, Sequence[float], np.ndarray],
    order: Optional[Tuple[int, int, int]] = None,
    auto: bool = True,
) -> Tuple[Any, Tuple[int, int, int], float, str]:
    """Fit an ARIMA model (with optional AIC grid search) to a time series.

    Returns ``(model_fit, order, aic, summary_str)``.
    """
    clean = _prepare_numeric_series(series, min_obs=MIN_OBSERVATIONS)

    if order is not None:
        target_order = tuple(int(x) for x in order)
        try:
            model_fit, summary_str = _fit_arima_single(clean, target_order, enforce_constraints=True)
        except Exception:
            model_fit, summary_str = _fit_arima_single(clean, target_order, enforce_constraints=False)
        return model_fit, target_order, float(model_fit.aic), summary_str

    if not auto:
        default_order = (1, 1, 1) if len(clean) >= 15 else (1, 0, 0)
        try:
            model_fit, summary_str = _fit_arima_single(clean, default_order, enforce_constraints=True)
        except Exception:
            model_fit, summary_str = _fit_arima_single(clean, default_order, enforce_constraints=False)
        return model_fit, default_order, float(model_fit.aic), summary_str

    best_fit = None
    best_summary = ""
    best_order: Optional[Tuple[int, int, int]] = None
    best_aic = float("inf")

    for candidate in DEFAULT_ARIMA_ORDERS:
        try:
            candidate_fit, candidate_summary = _fit_arima_single(
                clean, candidate, enforce_constraints=True
            )
            candidate_aic = float(candidate_fit.aic)
            if np.isfinite(candidate_aic) and candidate_aic < best_aic:
                best_fit = candidate_fit
                best_summary = candidate_summary
                best_order = candidate
                best_aic = candidate_aic
        except Exception:
            continue

    # Fallback to unconstrained (0, 0, 0) if all standard candidates failed
    if best_fit is None or best_order is None:
        fallback_order = (0, 0, 0)
        best_fit, best_summary = _fit_arima_single(
            clean, fallback_order, enforce_constraints=False
        )
        best_order = fallback_order
        best_aic = float(best_fit.aic)

    return best_fit, best_order, float(best_aic), best_summary


def fit_sarima(
    series: Union[pd.Series, pd.DataFrame, Sequence[float], np.ndarray],
    order: Optional[Tuple[int, int, int]] = None,
    seasonal_order: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Any, str]:
    """Fit a Seasonal ARIMA (SARIMAX) model and return ``(model_fit, summary_str)``."""
    clean = _prepare_numeric_series(series, min_obs=MIN_OBSERVATIONS)
    target_order = tuple(int(x) for x in order) if order is not None else (1, 1, 1)

    if seasonal_order is not None:
        target_seasonal = tuple(int(x) for x in seasonal_order)
    else:
        default_seasonal = (1, 1, 1, 12)
        min_needed = target_order[1] + default_seasonal[1] * default_seasonal[3] + 2
        if len(clean) >= min_needed:
            target_seasonal = default_seasonal
        elif len(clean) >= 12:
            target_seasonal = (1, 0, 0, max(2, len(clean) // 3))
        else:
            target_seasonal = (0, 0, 0, 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", ValueWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", RuntimeWarning)

        try:
            model = SARIMAX(
                clean,
                order=target_order,
                seasonal_order=target_seasonal,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            model_fit = model.fit(disp=False)
            summary_str = str(model_fit.summary())
        except Exception:
            fallback_period = min(target_seasonal[3], max(2, len(clean) // 3))
            fallback_seasonal = (
                (1, 0, 0, fallback_period) if len(clean) >= 12 else (0, 0, 0, 0)
            )
            model = SARIMAX(
                clean,
                order=(1, 0, 0),
                seasonal_order=fallback_seasonal,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            model_fit = model.fit(disp=False)
            summary_str = str(model_fit.summary())

    return model_fit, summary_str


def forecast(model_fit: Any, steps: int = 10) -> ForecastResult:
    """Forecast future values and confidence intervals from a fitted ARIMA/SARIMAX model.

    Returns a ``ForecastResult`` supporting both ``predicted, conf_int = forecast(...)``
    and dictionary-style access (``fc['predicted']``, ``fc['confidence_intervals']``).
    """
    if model_fit is None:
        raise ValueError("model_fit must not be None.")
    if int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValueWarning)
        warnings.simplefilter("ignore", UserWarning)
        forecast_obj = model_fit.get_forecast(steps=int(steps))
        predicted_values = forecast_obj.predicted_mean
        confidence_intervals = forecast_obj.conf_int()

    if not isinstance(predicted_values, pd.Series):
        predicted_values = pd.Series(predicted_values, name="predicted")
    if not isinstance(confidence_intervals, pd.DataFrame):
        confidence_intervals = pd.DataFrame(
            confidence_intervals, columns=["lower", "upper"]
        )

    return ForecastResult(predicted_values, confidence_intervals)


def train_test_split_timeseries(
    series: Union[pd.Series, pd.DataFrame, Sequence[float], np.ndarray],
    train_ratio: float = 0.8,
) -> Tuple[pd.Series, pd.Series]:
    """Split a time series chronologically into train and test segments without shuffling."""
    if not (0.0 < float(train_ratio) < 1.0):
        raise ValueError(f"train_ratio must be strictly between 0 and 1, got {train_ratio}.")

    clean = _prepare_numeric_series(series, min_obs=2)
    split_idx = int(len(clean) * float(train_ratio))
    split_idx = max(1, min(split_idx, len(clean) - 1))

    train = clean.iloc[:split_idx].copy()
    test = clean.iloc[split_idx:].copy()
    return train, test
