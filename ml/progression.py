"""Attack progression detection and alert generation for classified network flows."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Progression flags are statistical indicators based on model predictions, "
    "not confirmed intrusions. Always verify with additional evidence."
)

ATTACK_STAGES: dict[str, list[str]] = {
    "reconnaissance": ["Portscan", "Port Scan", "Reconnaissance", "Analysis", "Generic"],
    "initial_access": ["SSH-Patator", "FTP-Patator", "Brute Force", "Exploits", "Fuzzers"],
    "exploitation": [
        "Web Attack",
        "SQL Injection",
        "XSS",
        "Shellcode",
        "Worms",
        "Backdoor",
        "Backdoors",
    ],
    "dos_escalation": [
        "DoS",
        "DDoS",
        "Dos",
        "DoS Hulk",
        "DoS GoldenEye",
        "DoS slowloris",
        "DoS Slowhttptest",
    ],
    "exfiltration": ["Infiltration", "Bot", "Heartbleed"],
}

STAGE_ORDER: tuple[str, ...] = (
    "reconnaissance",
    "initial_access",
    "exploitation",
    "dos_escalation",
    "exfiltration",
)
STAGE_RANK: dict[str, int] = {stage: idx for idx, stage in enumerate(STAGE_ORDER)}

SEVERITY_ORDER: tuple[str, ...] = ("Low", "Medium", "High", "Critical")
SEVERITY_RANK: dict[str, int] = {level: idx for idx, level in enumerate(SEVERITY_ORDER)}

DEFAULT_SEVERITY_THRESHOLDS: dict[str, float] = {
    "low": 0.25,
    "medium": 0.50,
    "high": 0.75,
}

DEFAULT_THRESHOLD_CONFIG: dict[str, Any] = {
    "risk_threshold": 0.70,
    "escalation_windows": 3,
    "min_risk_delta": 0.0,
    "severity_thresholds": None,
}

_BENIGN_LABELS: frozenset[str] = frozenset(
    {"benign", "normal", "normal traffic", "legitimate", "none", ""}
)

# Precompute normalized label -> stage lookup for fast exact and substring matching.
_EXACT_LABEL_TO_STAGE: dict[str, str] = {}
_SUBSTRING_PATTERNS: list[tuple[str, str]] = []
for _stage_name, _labels in ATTACK_STAGES.items():
    for _lbl in _labels:
        _norm = _lbl.strip().lower()
        _EXACT_LABEL_TO_STAGE[_norm] = _stage_name
        _SUBSTRING_PATTERNS.append((_norm, _stage_name))
# Prefer longer keyword matches first (e.g., "web attack" before short tokens).
_SUBSTRING_PATTERNS.sort(key=lambda item: len(item[0]), reverse=True)

_STAGE_BASE_RISK: dict[str, float] = {
    "reconnaissance": 0.20,
    "initial_access": 0.40,
    "exploitation": 0.60,
    "dos_escalation": 0.70,
    "exfiltration": 0.85,
}


def _is_benign_label(label: Any) -> bool:
    """Return True if a label represents benign or empty traffic."""
    if label is None:
        return True
    if isinstance(label, float) and np.isnan(label):
        return True
    return str(label).strip().lower() in _BENIGN_LABELS


def _map_attack_to_stage(attack_label: Any) -> str | None:
    """Map an attack label string to a progression stage, or None if benign/unknown."""
    if _is_benign_label(attack_label):
        return None
    norm = str(attack_label).strip().lower()
    if norm in _EXACT_LABEL_TO_STAGE:
        return _EXACT_LABEL_TO_STAGE[norm]
    for pattern, stage in _SUBSTRING_PATTERNS:
        if pattern in norm or (len(norm) >= 3 and norm in pattern):
            return stage
    return None


def _extract_attack_list(attacks: Any) -> list[str]:
    """Normalize diverse attack-type representations into a list of non-benign strings."""
    if attacks is None:
        return []
    if isinstance(attacks, (list, tuple, set, np.ndarray, pd.Series)):
        items: list[str] = []
        for item in attacks:
            if not _is_benign_label(item):
                items.append(str(item).strip())
        return items
    if isinstance(attacks, Mapping):
        items = []
        for label, count in attacks.items():
            try:
                active = float(count) > 0
            except (TypeError, ValueError):
                active = bool(count)
            if active and not _is_benign_label(label):
                items.append(str(label).strip())
        return items
    try:
        if pd.isna(attacks):
            return []
    except (TypeError, ValueError):
        pass
    if isinstance(attacks, str):
        parts = [part.strip() for part in attacks.replace(";", ",").split(",")]
        return [part for part in parts if not _is_benign_label(part)]
    text = str(attacks).strip()
    return [] if _is_benign_label(text) else [text]


def _serialize_time(value: Any) -> Any:
    """Convert timestamps to ISO strings while keeping primitives intact."""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _find_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    """Find the first matching column name in a DataFrame (case-insensitive fallback)."""
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {str(c).lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    return None


def _extract_window_bounds(
    ts_data: pd.DataFrame,
) -> tuple[list[Any], list[Any]]:
    """Extract per-row window_start and window_end values from ts_data."""
    n_rows = len(ts_data)
    if n_rows == 0:
        return [], []

    start_col = _find_column(ts_data, ("window_start", "start_time", "start"))
    end_col = _find_column(ts_data, ("window_end", "end_time", "end"))
    time_col = _find_column(
        ts_data, ("timestamp", "time_window", "window", "time", "datetime", "date", "ds")
    )

    if start_col is not None and end_col is not None:
        starts = [_serialize_time(v) for v in ts_data[start_col].tolist()]
        ends = [_serialize_time(v) for v in ts_data[end_col].tolist()]
        return starts, ends

    if time_col is not None:
        times = [_serialize_time(v) for v in ts_data[time_col].tolist()]
        return times, times

    if isinstance(ts_data.index, pd.DatetimeIndex):
        times = [_serialize_time(v) for v in ts_data.index.tolist()]
        return times, times

    indices = [_serialize_time(v) for v in ts_data.index.tolist()]
    return indices, indices


def _extract_window_attacks(ts_data: pd.DataFrame) -> list[list[str]]:
    """Extract list of active attack types for each window row in ts_data."""
    n_rows = len(ts_data)
    if n_rows == 0:
        return []

    attack_col = _find_column(
        ts_data,
        (
            "attack_types",
            "attack_type",
            "attacks",
            "unique_attacks",
            "attack_labels",
            "labels",
            "top_attack",
        ),
    )
    if attack_col is not None:
        return [_extract_attack_list(v) for v in ts_data[attack_col].tolist()]

    # Fallback: check if columns match known attack labels with positive counts.
    known_cols = [col for col in ts_data.columns if _map_attack_to_stage(col) is not None]
    if not known_cols:
        return [[] for _ in range(n_rows)]

    result: list[list[str]] = []
    for _, row in ts_data.iterrows():
        active: list[str] = []
        for col in known_cols:
            try:
                if float(row[col]) > 0:
                    active.append(str(col))
            except (TypeError, ValueError):
                continue
        result.append(active)
    return result


def _to_float_list(values: Any) -> list[float]:
    """Convert an iterable or array-like of numeric values into floats."""
    out: list[float] = []
    for val in values:
        try:
            fval = float(val)
            out.append(0.0 if np.isnan(fval) else fval)
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def _extract_risk_series(
    ts_data: pd.DataFrame,
    risk_scores: Any,
) -> tuple[list[float], list[tuple[Any, Any, float]]]:
    """Resolve historical per-window risks and any forecasted risk entries.

    Returns:
        historical_risks: list of floats aligned to rows of ts_data.
        forecast_entries: list of (window_start, window_end, risk_score) tuples.
    """
    n_rows = len(ts_data)
    starts, ends = _extract_window_bounds(ts_data)
    historical: list[float] = []
    forecast_entries: list[tuple[Any, Any, float]] = []

    if risk_scores is not None:
        if isinstance(risk_scores, Mapping):
            hist_raw = (
                risk_scores.get("historical")
                or risk_scores.get("risk_scores")
                or risk_scores.get("scores")
                or risk_scores.get("observed")
            )
            fc_raw = (
                risk_scores.get("forecast")
                or risk_scores.get("forecasted")
                or risk_scores.get("forecast_scores")
                or risk_scores.get("yhat")
            )
            fc_times = (
                risk_scores.get("forecast_timestamps")
                or risk_scores.get("forecast_windows")
                or risk_scores.get("future_timestamps")
            )
            if hist_raw is not None:
                historical = _to_float_list(hist_raw)[:n_rows]
            if fc_raw is not None:
                fc_vals = _to_float_list(fc_raw)
                for idx, val in enumerate(fc_vals):
                    if fc_times is not None and idx < len(fc_times):
                        t_val = _serialize_time(fc_times[idx])
                        forecast_entries.append((t_val, t_val, val))
                    elif idx < n_rows and len(fc_vals) == n_rows:
                        forecast_entries.append((starts[idx], ends[idx], val))
                    else:
                        label = f"forecast+{idx + 1}"
                        forecast_entries.append((label, label, val))
        elif isinstance(risk_scores, pd.DataFrame):
            score_col = _find_column(
                risk_scores,
                ("forecast_risk", "forecasted_risk", "predicted_risk", "yhat", "risk_score", "risk"),
            )
            if score_col is not None:
                vals = _to_float_list(risk_scores[score_col].tolist())
                fc_starts, fc_ends = _extract_window_bounds(risk_scores)
                if len(vals) == n_rows and "forecast" not in score_col.lower() and score_col.lower() != "yhat":
                    historical = vals
                else:
                    for idx, val in enumerate(vals):
                        forecast_entries.append((fc_starts[idx], fc_ends[idx], val))
        else:
            vals = _to_float_list(risk_scores)
            historical = vals[:n_rows]
            if len(vals) > n_rows:
                for offset, val in enumerate(vals[n_rows:], start=1):
                    label = f"forecast+{offset}"
                    forecast_entries.append((label, label, val))

    if len(historical) < n_rows:
        risk_col = _find_column(ts_data, ("risk_score", "risk", "severity_score"))
        if risk_col is not None:
            historical = _to_float_list(ts_data[risk_col].tolist())
        else:
            # Derive normalized proxy from attack counts if no explicit risk scores were given.
            count_col = _find_column(
                ts_data,
                ("attack_count", "attack_counts", "num_attacks", "attacks_count", "total_attacks", "count"),
            )
            total_col = _find_column(ts_data, ("total_flows", "flow_count", "total_count", "total"))
            if count_col is not None:
                counts = np.asarray(_to_float_list(ts_data[count_col].tolist()), dtype=float)
                if total_col is not None:
                    totals = np.asarray(_to_float_list(ts_data[total_col].tolist()), dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratios = np.where(totals > 0, np.clip(counts / totals, 0.0, 1.0), 0.0)
                    historical = ratios.tolist()
                else:
                    max_c = float(np.max(counts)) if len(counts) > 0 else 0.0
                    historical = (counts / max_c).tolist() if max_c > 0 else [0.0] * n_rows
            else:
                historical = [0.0] * n_rows

    if not forecast_entries:
        fc_col = _find_column(
            ts_data, ("forecast_risk", "forecasted_risk", "predicted_risk", "yhat")
        )
        if fc_col is not None:
            for idx, val in enumerate(_to_float_list(ts_data[fc_col].tolist())):
                forecast_entries.append((starts[idx], ends[idx], val))

    return historical, forecast_entries


def _parse_threshold_config(threshold_config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Parse user threshold configuration with defaults and common key aliases."""
    cfg = dict(DEFAULT_THRESHOLD_CONFIG)
    if not threshold_config:
        return cfg

    lower_cfg = {str(k).lower(): v for k, v in threshold_config.items()}
    for key in ("risk_threshold", "forecast_threshold", "alert_threshold", "threshold", "high_risk_threshold"):
        if key in lower_cfg and lower_cfg[key] is not None:
            cfg["risk_threshold"] = float(lower_cfg[key])
            break

    for key in ("escalation_windows", "monotonic_windows", "min_escalation_windows", "n_windows", "window_count"):
        if key in lower_cfg and lower_cfg[key] is not None:
            cfg["escalation_windows"] = max(2, int(lower_cfg[key]))
            break

    for key in ("min_risk_delta", "min_increase"):
        if key in lower_cfg and lower_cfg[key] is not None:
            cfg["min_risk_delta"] = float(lower_cfg[key])
            break

    for key in ("severity_thresholds", "thresholds"):
        if key in lower_cfg:
            cfg["severity_thresholds"] = lower_cfg[key]
            break

    return cfg


def classify_severity(
    risk_score: float,
    thresholds: Mapping[str, float] | None = None,
) -> str:
    """Map a numeric risk score to a severity label ('Low', 'Medium', 'High', 'Critical').

    Default thresholds: Low < 0.25, Medium < 0.5, High < 0.75, Critical >= 0.75.
    """
    try:
        score = float(risk_score)
        if np.isnan(score):
            score = 0.0
    except (TypeError, ValueError):
        score = 0.0

    if thresholds is None:
        low_max = DEFAULT_SEVERITY_THRESHOLDS["low"]
        med_max = DEFAULT_SEVERITY_THRESHOLDS["medium"]
        high_max = DEFAULT_SEVERITY_THRESHOLDS["high"]
    else:
        norm = {str(k).strip().lower(): float(v) for k, v in thresholds.items()}
        if "critical" in norm and "low" not in norm:
            # Support lower-bound style dicts: {'medium': 0.25, 'high': 0.5, 'critical': 0.75}.
            if score >= norm["critical"]:
                return "Critical"
            if score >= norm.get("high", DEFAULT_SEVERITY_THRESHOLDS["medium"]):
                return "High"
            if score >= norm.get("medium", DEFAULT_SEVERITY_THRESHOLDS["low"]):
                return "Medium"
            return "Low"
        low_max = norm.get("low", DEFAULT_SEVERITY_THRESHOLDS["low"])
        med_max = norm.get("medium", DEFAULT_SEVERITY_THRESHOLDS["medium"])
        high_max = norm.get("high", DEFAULT_SEVERITY_THRESHOLDS["high"])

    if score < low_max:
        return "Low"
    if score < med_max:
        return "Medium"
    if score < high_max:
        return "High"
    return "Critical"


def detect_stage_transition(
    window_attacks_prev: Any,
    window_attacks_curr: Any,
) -> tuple[bool, str | None, str | None]:
    """Check whether consecutive windows show forward attack-stage progression.

    Returns:
        (transition_detected, from_stage, to_stage)
    """
    prev_attacks = _extract_attack_list(window_attacks_prev)
    curr_attacks = _extract_attack_list(window_attacks_curr)

    prev_stages = {s for a in prev_attacks if (s := _map_attack_to_stage(a)) is not None}
    curr_stages = {s for a in curr_attacks if (s := _map_attack_to_stage(a)) is not None}

    if not prev_stages or not curr_stages:
        return False, None, None

    max_prev_rank = max(STAGE_RANK[s] for s in prev_stages)
    # Require a newly reached stage strictly higher than all stages in the previous window.
    higher_new_stages = [s for s in curr_stages if STAGE_RANK[s] > max_prev_rank]
    if not higher_new_stages:
        return False, None, None

    to_stage = max(higher_new_stages, key=lambda s: STAGE_RANK[s])
    from_stage = max(prev_stages, key=lambda s: STAGE_RANK[s])
    return True, from_stage, to_stage


def detect_progression(
    ts_data: pd.DataFrame,
    risk_scores: Any = None,
    threshold_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect stage transitions, risk escalations, and threshold breaches across windows.

    Args:
        ts_data: DataFrame with time windows, attack counts, and attack types per window.
        risk_scores: Optional historical/forecasted risk scores aligned with ts_data or as
            a dict/DataFrame containing forecast values.
        threshold_config: Optional dict overriding 'risk_threshold', 'escalation_windows',
            'min_risk_delta', and 'severity_thresholds'.

    Returns:
        List of progression alert dicts with keys:
        window_start, window_end, alert_type, severity, description, evidence.
    """
    if ts_data is None or len(ts_data) == 0:
        return []

    cfg = _parse_threshold_config(threshold_config)
    sev_thresholds = cfg["severity_thresholds"]
    starts, ends = _extract_window_bounds(ts_data)
    window_attacks = _extract_window_attacks(ts_data)
    historical_risks, forecast_entries = _extract_risk_series(ts_data, risk_scores)

    alerts: list[dict[str, Any]] = []

    # 1. Stage transitions between consecutive windows and multi-stage sequences.
    active_sequence: list[str] = []
    for idx in range(1, len(ts_data)):
        detected, from_stage, to_stage = detect_stage_transition(
            window_attacks[idx - 1], window_attacks[idx]
        )
        if not detected or from_stage is None or to_stage is None:
            continue

        if not active_sequence or active_sequence[-1] != from_stage:
            active_sequence = [from_stage, to_stage]
        else:
            active_sequence.append(to_stage)

        stage_risk = _STAGE_BASE_RISK.get(to_stage, 0.5)
        if len(active_sequence) >= 3:
            stage_risk = max(stage_risk, 0.80)
        window_risk = historical_risks[idx] if idx < len(historical_risks) else 0.0
        severity = classify_severity(max(stage_risk, window_risk), sev_thresholds)

        seq_str = " -> ".join(active_sequence)
        alerts.append(
            {
                "window_start": starts[idx - 1],
                "window_end": ends[idx],
                "alert_type": "stage_transition",
                "severity": severity,
                "description": (
                    f"Attack stage progression detected: {from_stage} -> {to_stage} "
                    f"(sequence: {seq_str})."
                ),
                "evidence": {
                    "from_stage": from_stage,
                    "to_stage": to_stage,
                    "stage_sequence": list(active_sequence),
                    "prev_attacks": window_attacks[idx - 1],
                    "curr_attacks": window_attacks[idx],
                    "window_index": idx,
                    "disclaimer": DISCLAIMER,
                },
            }
        )

    # 2. Monotonic risk escalation over N consecutive windows.
    min_windows = cfg["escalation_windows"]
    min_delta = cfg["min_risk_delta"]
    n_risk = len(historical_risks)
    if n_risk >= min_windows:
        run_start = 0
        for idx in range(1, n_risk + 1):
            increasing = idx < n_risk and historical_risks[idx] > historical_risks[idx - 1]
            if not increasing:
                run_end = idx - 1
                run_len = run_end - run_start + 1
                total_increase = historical_risks[run_end] - historical_risks[run_start]
                if run_len >= min_windows and total_increase > min_delta:
                    peak_risk = historical_risks[run_end]
                    alerts.append(
                        {
                            "window_start": starts[run_start],
                            "window_end": ends[run_end],
                            "alert_type": "risk_escalation",
                            "severity": classify_severity(peak_risk, sev_thresholds),
                            "description": (
                                f"Monotonic risk escalation over {run_len} consecutive windows "
                                f"({historical_risks[run_start]:.2f} -> {peak_risk:.2f})."
                            ),
                            "evidence": {
                                "window_count": run_len,
                                "start_risk": historical_risks[run_start],
                                "end_risk": peak_risk,
                                "total_increase": round(total_increase, 6),
                                "risk_values": historical_risks[run_start : run_end + 1],
                                "disclaimer": DISCLAIMER,
                            },
                        }
                    )
                run_start = idx

    # 3. Threshold breaches (prefer forecasted risk when available, else observed window risks).
    risk_threshold = cfg["risk_threshold"]
    breach_candidates = (
        [(w_s, w_e, score, "forecast") for w_s, w_e, score in forecast_entries]
        if forecast_entries
        else [(starts[i], ends[i], historical_risks[i], "observed_risk") for i in range(n_risk)]
    )
    for w_start, w_end, score, source in breach_candidates:
        if score > risk_threshold:
            label = "Forecasted risk" if source == "forecast" else "Window risk"
            alerts.append(
                {
                    "window_start": w_start,
                    "window_end": w_end,
                    "alert_type": "threshold_breach",
                    "severity": classify_severity(score, sev_thresholds),
                    "description": (
                        f"{label} ({score:.2f}) exceeds configured threshold ({risk_threshold:.2f})."
                    ),
                    "evidence": {
                        "risk_score": score,
                        "threshold": risk_threshold,
                        "source": source,
                        "disclaimer": DISCLAIMER,
                    },
                }
            )

    return alerts


def _alert_matches_window(
    alert: Mapping[str, Any],
    w_start: Any,
    w_end: Any,
) -> bool:
    """Return True if an alert applies to the given window bounds."""
    a_start = alert.get("window_start")
    a_end = alert.get("window_end")
    if a_start == w_start or a_end == w_end or a_end == w_start:
        return True
    if a_start is None or a_end is None:
        return False

    try:
        # Compare numerically or as parsed timestamps when possible.
        if isinstance(w_start, (int, float)) and isinstance(a_start, (int, float)):
            return a_start <= w_end and a_end >= w_start
        ts_ws, ts_we = pd.Timestamp(w_start), pd.Timestamp(w_end)
        ts_as, ts_ae = pd.Timestamp(a_start), pd.Timestamp(a_end)
        return ts_as <= ts_we and ts_ae >= ts_ws
    except (TypeError, ValueError):
        return False


def get_progression_timeline(
    alerts: Sequence[Mapping[str, Any]] | None,
    ts_data: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build timeline records combining time-window metrics and progression alerts.

    Returns:
        List of dicts with keys: time, risk_score, severity, alert_description, attack_types.
    """
    alert_list = list(alerts or [])
    if ts_data is None or len(ts_data) == 0:
        return [
            {
                "time": a.get("window_end", a.get("window_start")),
                "risk_score": float(a.get("evidence", {}).get("risk_score", 0.0)),
                "severity": a.get("severity", "Low"),
                "alert_description": a.get("description", ""),
                "attack_types": [],
            }
            for a in alert_list
        ]

    starts, ends = _extract_window_bounds(ts_data)
    historical_risks, _ = _extract_risk_series(ts_data, risk_scores=None)
    window_attacks = _extract_window_attacks(ts_data)

    timeline: list[dict[str, Any]] = []
    matched_alert_indices: set[int] = set()

    for idx in range(len(ts_data)):
        w_start, w_end = starts[idx], ends[idx]
        risk_score = historical_risks[idx] if idx < len(historical_risks) else 0.0
        matching = []
        for a_idx, alert in enumerate(alert_list):
            if _alert_matches_window(alert, w_start, w_end):
                matching.append(alert)
                matched_alert_indices.add(a_idx)

        if matching:
            highest_alert = max(
                matching,
                key=lambda a: SEVERITY_RANK.get(str(a.get("severity", "Low")), 0),
            )
            severity = str(highest_alert.get("severity", classify_severity(risk_score)))
            alert_description = " | ".join(
                str(a["description"]) for a in matching if a.get("description")
            )
        else:
            severity = classify_severity(risk_score)
            alert_description = ""

        timeline.append(
            {
                "time": w_start,
                "risk_score": risk_score,
                "severity": severity,
                "alert_description": alert_description,
                "attack_types": window_attacks[idx],
            }
        )

    # Append any out-of-range forecast alerts so visualization still reflects future breaches.
    for a_idx, alert in enumerate(alert_list):
        if a_idx in matched_alert_indices:
            continue
        evidence = alert.get("evidence") or {}
        score = float(evidence.get("risk_score", 0.0))
        timeline.append(
            {
                "time": alert.get("window_end", alert.get("window_start")),
                "risk_score": score,
                "severity": str(alert.get("severity", classify_severity(score))),
                "alert_description": str(alert.get("description", "")),
                "attack_types": [],
            }
        )

    return timeline


def generate_alert_feed(
    predictions: Sequence[Any] | np.ndarray | pd.Series,
    probabilities: Sequence[Any] | np.ndarray | pd.DataFrame | None,
    class_names: Sequence[str] | Mapping[int, str],
    timestamps: Sequence[Any] | None = None,
    top_n: int = 100,
) -> pd.DataFrame:
    """Convert model predictions into a prioritized alert feed DataFrame.

    Columns: timestamp, predicted_class, confidence, severity, flagged.
    """
    columns = ["timestamp", "predicted_class", "confidence", "severity", "flagged"]
    preds = list(predictions) if predictions is not None else []
    if not preds:
        return pd.DataFrame(columns=columns)

    n_samples = len(preds)
    if timestamps is not None:
        if len(timestamps) != n_samples:
            raise ValueError(
                f"Length of timestamps ({len(timestamps)}) must match predictions ({n_samples})."
            )
        ts_values = [_serialize_time(t) for t in timestamps]
    else:
        ts_values = list(range(n_samples))

    # Build index lookup for class_names whether sequence or mapping.
    if isinstance(class_names, Mapping):
        idx_to_name = {int(k): str(v) for k, v in class_names.items()}
        name_to_idx = {str(v): int(k) for k, v in class_names.items()}
    else:
        name_list = [str(c) for c in class_names]
        idx_to_name = dict(enumerate(name_list))
        name_to_idx = {name: idx for idx, name in idx_to_name.items()}

    prob_arr = np.asarray(probabilities, dtype=float) if probabilities is not None else None
    if prob_arr is not None and len(prob_arr) != n_samples:
        raise ValueError(
            f"Length of probabilities ({len(prob_arr)}) must match predictions ({n_samples})."
        )

    records: list[dict[str, Any]] = []
    for i, raw_pred in enumerate(preds):
        if isinstance(raw_pred, (int, np.integer)) and int(raw_pred) in idx_to_name:
            pred_idx = int(raw_pred)
            pred_class = idx_to_name[pred_idx]
        else:
            pred_class = str(raw_pred)
            pred_idx = name_to_idx.get(pred_class, -1)

        if prob_arr is None:
            confidence = 1.0
        elif prob_arr.ndim == 1:
            confidence = float(prob_arr[i])
        else:
            row_probs = prob_arr[i]
            if 0 <= pred_idx < len(row_probs):
                confidence = float(row_probs[pred_idx])
            else:
                confidence = float(np.max(row_probs))

        if np.isnan(confidence):
            confidence = 0.0
        confidence = float(np.clip(confidence, 0.0, 1.0))

        flagged = not _is_benign_label(pred_class)
        severity = classify_severity(confidence) if flagged else "Low"

        records.append(
            {
                "timestamp": ts_values[i],
                "predicted_class": pred_class,
                "confidence": confidence,
                "severity": severity,
                "flagged": flagged,
            }
        )

    df = pd.DataFrame(records, columns=columns)
    df = df.sort_values(
        by=["flagged", "confidence"],
        ascending=[False, False],
        kind="mergesort",
    )
    if top_n is not None and top_n > 0:
        df = df.head(int(top_n))
    return df.reset_index(drop=True)


__all__ = [
    "ATTACK_STAGES",
    "DISCLAIMER",
    "STAGE_ORDER",
    "classify_severity",
    "detect_progression",
    "detect_stage_transition",
    "generate_alert_feed",
    "get_progression_timeline",
]
