"""Risk scoring regression module for network attack progression analysis."""

import re
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


SEVERITY_SCALE = {
    'benign': 0,
    'reconnaissance': 1,
    'brute_force': 2,
    'exploit': 3,
    'dos': 4,
    'exfiltration': 5,
}

DEFAULT_ATTACK_WEIGHT = 2

_EXFIL_RE = re.compile(
    r'(exfil|ransomware|rootkit|data[_\s-]?theft|command[_\s-]?and[_\s-]?control|\bc2\b|privilege[_\s-]?escalation)'
)
_DOS_RE = re.compile(
    r'(ddos|\bdos\b|dos[_\s-]|hulk|goldeneye|slowloris|slowhttptest|flood|amplification)'
)
_EXPLOIT_RE = re.compile(
    r'(exploit|sql|injection|heartbleed|shellcode|backdoor|worm|\bbot\b|botnet|infiltration|malware|trojan|overflow|\brce\b)'
)
_BRUTE_WEB_RE = re.compile(
    r'(brute|patator|xss|web[_\s-]?attack|generic|spoof|mitm|password|credential)'
)
_RECON_RE = re.compile(
    r'(recon|scan|portscan|port[_\s-]?scan|probe|fuzz|analysis|discovery|sniff|enum)'
)
_BENIGN_LABELS = {'benign', 'normal', 'legitimate', 'clean', '0', '0.0', ''}


def get_severity_weight(attack_label):
    """Map an attack label to a 0-5 severity weight using CIC-IDS2017 and UNSW-NB15 patterns.

    Scale:
        0: Benign / Normal
        1: Reconnaissance / Scanning / Fuzzing / Analysis
        2: Brute Force / Web Attack (XSS) / Generic / Unknown attack (default)
        3: Exploit / Injection / Backdoor / Shellcode / Worms / Bot / Infiltration
        4: DoS / DDoS
        5: Exfiltration / Ransomware / C2 / Rootkit
    """
    if attack_label is None or (isinstance(attack_label, float) and np.isnan(attack_label)):
        return 0

    label = str(attack_label).strip().lower()
    if label in _BENIGN_LABELS or 'benign' in label or 'normal' in label:
        return SEVERITY_SCALE['benign']
    if _EXFIL_RE.search(label):
        return SEVERITY_SCALE['exfiltration']
    if _DOS_RE.search(label):
        return SEVERITY_SCALE['dos']
    if _EXPLOIT_RE.search(label):
        return SEVERITY_SCALE['exploit']
    if _BRUTE_WEB_RE.search(label):
        return SEVERITY_SCALE['brute_force']
    if _RECON_RE.search(label):
        return SEVERITY_SCALE['reconnaissance']
    return DEFAULT_ATTACK_WEIGHT


def _assign_time_windows(df, timestamp_col, window_minutes):
    """Assign each row in a copy of df to a time window bucket."""
    if window_minutes <= 0:
        raise ValueError("window_minutes must be positive")

    work_df = df.copy()
    if timestamp_col and timestamp_col in work_df.columns:
        parsed_ts = pd.to_datetime(work_df[timestamp_col], errors='coerce')
        valid_mask = parsed_ts.notna()
        if valid_mask.any():
            work_df = work_df.loc[valid_mask].copy()
            work_df['_ts'] = parsed_ts.loc[valid_mask]
            work_df = work_df.sort_values('_ts')
            work_df['_window'] = work_df['_ts'].dt.floor(f'{int(window_minutes)}min')
            return work_df

    # Fallback for datasets without a usable timestamp column: sequential flow windows
    n_rows = len(work_df)
    target_span_minutes = max(int(window_minutes) * 15, 100)
    target_windows = max(1, target_span_minutes // int(window_minutes))
    flows_per_window = max(1, int(np.ceil(n_rows / target_windows)))

    window_indices = np.arange(n_rows) // flows_per_window
    base_ts = pd.Timestamp('2024-01-01 00:00:00')
    work_df['_window'] = base_ts + pd.to_timedelta(window_indices * int(window_minutes), unit='min')
    return work_df


def compute_risk_scores(df, target_col, timestamp_col=None, window_minutes=5):
    """Aggregate network flows into time windows and compute risk scoring features.

    Returns a DataFrame containing per-window statistics:
        - time_window: Window start timestamp (ISO string)
        - total_flows: Total flow count in window
        - attack_count: Non-benign flow count in window
        - attack_fraction: attack_count / total_flows
        - unique_attack_types: Count of distinct non-benign attack labels
        - weighted_risk_score: Sum of severity weights across flows in the window
        - dominant_attack: Most frequent non-benign label (or 'BENIGN')
        - risk_score: Normalized 0-100 window risk score
    """
    if df is None or len(df) == 0:
        raise ValueError("Input DataFrame must not be empty")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    work_df = _assign_time_windows(df, timestamp_col, window_minutes)

    unique_labels = work_df[target_col].unique()
    weight_map = {lbl: get_severity_weight(lbl) for lbl in unique_labels}
    work_df['_severity'] = work_df[target_col].map(weight_map).astype(float)
    work_df['_is_attack'] = work_df['_severity'] > 0

    records = []
    for window_ts, group in work_df.groupby('_window', sort=True):
        total_flows = int(len(group))
        attack_mask = group['_is_attack']
        attack_count = int(attack_mask.sum())
        attack_fraction = float(attack_count / total_flows) if total_flows > 0 else 0.0

        attack_labels = group.loc[attack_mask, target_col]
        unique_attack_types = int(attack_labels.nunique()) if attack_count > 0 else 0
        dominant_attack = str(attack_labels.mode().iloc[0]) if attack_count > 0 else 'BENIGN'

        weighted_risk_score = float(group['_severity'].sum())
        max_possible = total_flows * float(SEVERITY_SCALE['exfiltration'])
        risk_score = float((weighted_risk_score / max_possible) * 100.0) if max_possible > 0 else 0.0

        records.append({
            'time_window': window_ts.strftime('%Y-%m-%d %H:%M:%S'),
            'total_flows': total_flows,
            'attack_count': attack_count,
            'attack_fraction': round(attack_fraction, 6),
            'unique_attack_types': unique_attack_types,
            'weighted_risk_score': round(weighted_risk_score, 4),
            'dominant_attack': dominant_attack,
            'risk_score': round(risk_score, 4),
        })

    return pd.DataFrame(records)


def train_risk_regression(X, y_risk, model_type='random_forest'):
    """Train a regression model to predict window risk scores.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y_risk: Target risk scores of shape (n_samples,).
        model_type: One of 'linear', 'ridge', 'lasso', 'random_forest'.

    Returns:
        Tuple of (trained_model, training_time_seconds).
    """
    model_key = str(model_type).strip().lower()
    if model_key == 'linear':
        model = LinearRegression()
    elif model_key == 'ridge':
        model = Ridge(alpha=1.0, random_state=42)
    elif model_key == 'lasso':
        model = Lasso(alpha=0.1, max_iter=5000, random_state=42)
    elif model_key == 'random_forest':
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    else:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. "
            "Expected one of: 'linear', 'ridge', 'lasso', 'random_forest'."
        )

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y_risk, dtype=float)

    start_time = time.perf_counter()
    model.fit(X_arr, y_arr)
    training_time = round(float(time.perf_counter() - start_time), 6)

    return model, training_time


def predict_risk(model, X):
    """Predict risk scores using a trained regression model."""
    if model is None:
        raise ValueError("Trained model must not be None")
    X_arr = np.asarray(X, dtype=float)
    return np.asarray(model.predict(X_arr), dtype=float)


def evaluate_regression(model, X_test, y_test):
    """Evaluate a trained regression model and return metrics and plot data."""
    y_true = np.asarray(y_test, dtype=float)
    y_pred = predict_risk(model, X_test)

    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))

    if len(y_true) >= 2:
        r2 = float(r2_score(y_true, y_pred))
        if np.isnan(r2):
            r2 = 0.0
    else:
        r2 = 0.0

    residuals = (y_true - y_pred).tolist()
    actual_list = y_true.tolist()
    pred_list = y_pred.tolist()

    return {
        'rmse': round(rmse, 6),
        'mae': round(mae, 6),
        'r2': round(r2, 6),
        'mse': round(mse, 6),
        'predictions': pred_list,
        'actual_vs_predicted': {
            'actual': actual_list,
            'predicted': pred_list,
        },
        'residuals': residuals,
    }
