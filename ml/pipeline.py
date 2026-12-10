
import os, json, time, traceback
import pandas as pd
import numpy as np
import joblib

from ml.preprocessing import preprocess_dataset, get_dataset_info, validate_upload
from ml.imbalance import apply_imbalance_strategy, compare_imbalance_strategies, get_class_distribution
from ml.classification import (AVAILABLE_MODELS, train_model, tune_hyperparameters,
                                cross_validate_model, get_learning_curve_data,
                                get_validation_curve_data, save_model, load_model, predict_single)
from ml.evaluation import evaluate_model, get_roc_curve_data, get_error_analysis, compare_models
from ml.explainability import (get_feature_importance, get_permutation_importance,
                                get_shap_values, get_shap_summary_plot,
                                get_lime_explanation, generate_plain_explanation,
                                get_shap_force_plot_data)
from ml.regression import compute_risk_scores, train_risk_regression, evaluate_regression
from ml.timeseries import (create_time_series, compute_moving_averages, check_stationarity,
                           fit_arima, fit_sarima, forecast, train_test_split_timeseries)
from ml.progression import (detect_progression, generate_alert_feed, get_progression_timeline,
                            classify_severity, DISCLAIMER)


class AnalysisState:
    """Holds the full state of an analysis session."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.df = None
        self.dataset_info = None
        self.target_col = None
        self.timestamp_col = None
        self.preprocess_result = None
        self.imbalance_strategy = 'none'
        self.imbalance_result = None
        self.imbalance_comparison = None
        self.trained_models = {}   # name -> (model, train_time)
        self.evaluation_results = {}  # name -> eval_dict
        self.best_model_name = None
        self.best_model = None
        self.tuning_results = {}
        self.cv_results = {}
        self.learning_curves = {}
        self.validation_curves = {}
        self.feature_importance = None
        self.shap_data = None
        self.regression_result = None
        self.timeseries_result = None
        self.progression_result = None
        self.alert_feed = None
        self.report_data = None

    def to_summary(self):
        return {
            'dataset_loaded': self.df is not None,
            'dataset_shape': list(self.df.shape) if self.df is not None else None,
            'target_col': self.target_col,
            'preprocessed': self.preprocess_result is not None,
            'models_trained': list(self.trained_models.keys()),
            'best_model': self.best_model_name,
            'progression_detected': self.progression_result is not None,
        }


# Global state instance
state = AnalysisState()


def load_dataset(filepath, filename):
    """Load dataset from uploaded file."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == '.csv':
        df = pd.read_csv(filepath, low_memory=False)
    elif ext in ('.xls', '.xlsx'):
        df = pd.read_excel(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    df.columns = df.columns.str.strip()
    state.df = df
    state.dataset_info = get_dataset_info(df)
    return state.dataset_info


def set_columns(target_col, timestamp_col=None):
    """Set the target and timestamp columns."""
    if state.df is None:
        raise ValueError("No dataset loaded")
    if target_col:
        target_col = target_col.strip()
    if timestamp_col:
        timestamp_col = timestamp_col.strip()
    if target_col not in state.df.columns:
        raise ValueError(f"Column '{target_col}' not found. Available columns: {list(state.df.columns[:10])}...")
    if timestamp_col and timestamp_col not in state.df.columns:
        raise ValueError(f"Column '{timestamp_col}' not found")
    state.target_col = target_col
    state.timestamp_col = timestamp_col
    dist = get_class_distribution(state.df[target_col])
    return dist


def run_preprocessing(options=None):
    """Run the preprocessing pipeline."""
    if state.df is None or state.target_col is None:
        raise ValueError("Dataset and target column must be set first")
    result = preprocess_dataset(state.df, state.target_col, state.timestamp_col, options)
    state.preprocess_result = result
    return result['summary']


def run_imbalance(strategy='none'):
    """Apply imbalance handling strategy."""
    if state.preprocess_result is None:
        raise ValueError("Run preprocessing first")
    pr = state.preprocess_result
    result = apply_imbalance_strategy(pr['X_train'], pr['y_train'], strategy=strategy)
    state.imbalance_strategy = strategy
    state.imbalance_result = result
    return {
        'strategy': strategy,
        'distribution_before': result['distribution_before'],
        'distribution_after': result['distribution_after'],
    }


def run_imbalance_comparison():
    """Compare all imbalance strategies."""
    if state.preprocess_result is None:
        raise ValueError("Run preprocessing first")
    pr = state.preprocess_result
    comparison = compare_imbalance_strategies(pr['X_train'], pr['y_train'], pr['X_val'], pr['y_val'])
    state.imbalance_comparison = comparison
    return comparison


def run_training(model_names, tune=False, cv_folds=3):
    """Train selected models."""
    if state.preprocess_result is None:
        raise ValueError("Run preprocessing first")
    pr = state.preprocess_result
    X_train = state.imbalance_result['X_resampled'] if state.imbalance_result else pr['X_train']
    y_train = state.imbalance_result['y_resampled'] if state.imbalance_result else pr['y_train']
    class_weights = None
    if state.imbalance_result and 'class_weights' in state.imbalance_result:
        class_weights = state.imbalance_result.get('class_weights')

    results = {}
    for name in model_names:
        try:
            if tune:
                t0 = time.perf_counter()
                best_model, best_params, cv_res = tune_hyperparameters(
                    X_train, y_train, name, cv=cv_folds, class_weights=class_weights)
                train_time = time.perf_counter() - t0
                state.tuning_results[name] = {'best_params': best_params, 'cv_results': cv_res}
                model = best_model
            else:
                model, train_time = train_model(X_train, y_train, name, class_weights=class_weights)

            state.trained_models[name] = (model, train_time)
            # Evaluate
            eval_res = evaluate_model(model, pr['X_test'], pr['y_test'], pr.get('label_encoder'))
            eval_res['training_time'] = train_time
            state.evaluation_results[name] = eval_res
            results[name] = {'status': 'success', 'training_time': train_time,
                             'accuracy': eval_res['accuracy'], 'f1_macro': eval_res['f1_macro']}
        except Exception as e:
            results[name] = {'status': 'error', 'error': str(e)}

    # Determine best model
    if state.evaluation_results:
        best = max(state.evaluation_results.items(), key=lambda x: x[1].get('f1_macro', 0))
        state.best_model_name = best[0]
        state.best_model = state.trained_models[best[0]][0]
        # Save best model
        model_path = os.path.join('models', f'best_model_{best[0]}.joblib')
        save_model(best[1], model_path)

    return results


def run_evaluation(model_name=None):
    """Get evaluation results."""
    if model_name:
        if model_name not in state.evaluation_results:
            raise ValueError(f"Model '{model_name}' not evaluated yet")
        return state.evaluation_results[model_name]
    return state.evaluation_results


def run_model_comparison():
    """Compare all trained models."""
    if not state.evaluation_results:
        raise ValueError("No models evaluated yet")
    comparison = compare_models(state.evaluation_results)
    return comparison


def run_explainability(model_name=None, instance_idx=None):
    """Run explainability analysis."""
    if not state.trained_models:
        raise ValueError("No models trained yet")
    name = model_name or state.best_model_name
    model = state.trained_models[name][0]
    pr = state.preprocess_result
    feature_names = pr['feature_names']

    result = {}
    # Feature importance
    fi = get_feature_importance(model, feature_names)
    result['feature_importance'] = fi

    # Permutation importance (optimized sample size for fast response)
    pi = get_permutation_importance(model, pr['X_test'][:80], pr['y_test'][:80], feature_names, n_repeats=3)
    result['permutation_importance'] = pi

    # SHAP (subsample for instant computation)
    X_sample = pr['X_test'][:50]
    shap_raw = get_shap_values(model, X_sample, feature_names)
    if shap_raw:
        # Handle both tuple (shap_values, expected_value, feature_names) and dict returns
        if isinstance(shap_raw, tuple):
            shap_vals, expected_val, shap_fnames = shap_raw
            shap_data = {'shap_values': shap_vals, 'expected_value': expected_val, 'feature_names': shap_fnames}
        else:
            shap_data = shap_raw
            shap_vals = shap_data.get('shap_values')
        try:
            le_obj = pr.get('label_encoder', None)
            class_names_shap = list(le_obj.classes_) if le_obj else None
            result['shap_summary_plot'] = get_shap_summary_plot(
                shap_vals, X_sample, feature_names, class_names_shap)
            result['shap_available'] = True
            result['shap_values'] = shap_data  # Store for later use
        except Exception as e:
            result['shap_available'] = False
            result['shap_error'] = str(e)
    else:
        result['shap_available'] = False
        result['shap_message'] = (
            "SHAP analysis is only available for tree-based and linear models "
            "(Decision Tree, Random Forest, Gradient Boosting, XGBoost, Logistic Regression). "
            "Feature importance and permutation importance are shown above instead."
        )

    # LIME for specific instance
    le = pr.get('label_encoder')
    class_names = list(le.classes_) if le else None
    if instance_idx is not None:
        lime_exp = get_lime_explanation(
            model, pr['X_train'][:500], pr['X_test'][instance_idx],
            feature_names, class_names)
        if lime_exp:
            lime_exp['plain_explanation'] = generate_plain_explanation(
                lime_exp['feature_weights'], lime_exp['predicted_class'], class_names)
        result['lime_explanation'] = lime_exp

    state.shap_data = result
    return result


def run_regression_analysis(window_minutes=5):
    """Run risk scoring regression."""
    if state.df is None or state.target_col is None:
        raise ValueError("Dataset and target column must be set")
    pr = state.preprocess_result
    risk_df = compute_risk_scores(state.df, state.target_col, state.timestamp_col, window_minutes)

    result = {'risk_scores': risk_df.to_dict('records')}
    # Train regression if enough data
    if len(risk_df) > 10:
        feature_cols = [c for c in risk_df.columns if c not in ['risk_score', 'time_window', 'dominant_attack']]
        if feature_cols:
            X_risk = risk_df[feature_cols].values
            y_risk = risk_df['risk_score'].values
            split = int(len(X_risk) * 0.8)
            X_tr, X_te = X_risk[:split], X_risk[split:]
            y_tr, y_te = y_risk[:split], y_risk[split:]

            models_res = {}
            for mtype in ['linear', 'ridge', 'random_forest']:
                try:
                    model, tt = train_risk_regression(X_tr, y_tr, model_type=mtype)
                    eval_r = evaluate_regression(model, X_te, y_te)
                    eval_r['training_time'] = tt
                    models_res[mtype] = eval_r
                except Exception as e:
                    models_res[mtype] = {'error': str(e)}
            result['regression_models'] = models_res

    state.regression_result = result
    return result


def run_timeseries_analysis(window_minutes=5):
    """Run time series and progression detection."""
    if state.df is None or state.target_col is None:
        raise ValueError("Dataset and target column must be set")

    ts_data = create_time_series(state.df, state.target_col, state.timestamp_col, window_minutes)
    result = {'time_series': ts_data.to_dict('records')}

    # Moving averages
    if 'attack_fraction' in ts_data.columns and len(ts_data) > 3:
        ma_data = compute_moving_averages(ts_data['attack_fraction'])
        result['moving_averages'] = ma_data.to_dict('records')

    # Stationarity
    if 'risk_score' in ts_data.columns and len(ts_data) > 10:
        stat = check_stationarity(ts_data['risk_score'])
        result['stationarity'] = stat

    # ARIMA
    if 'risk_score' in ts_data.columns and len(ts_data) > 20:
        try:
            train_ts, test_ts = train_test_split_timeseries(ts_data['risk_score'])
            model_fit, order, aic, summary = fit_arima(train_ts)
            fc = forecast(model_fit, steps=len(test_ts))
            result['arima'] = {
                'order': order, 'aic': aic,
                'forecast': fc['predicted'].tolist() if hasattr(fc['predicted'], 'tolist') else list(fc['predicted']),
                'actual_test': test_ts.tolist() if hasattr(test_ts, 'tolist') else list(test_ts),
            }
        except Exception as e:
            result['arima'] = {'error': str(e)}

    # Progression detection
    progression = detect_progression(ts_data)
    result['progression_alerts'] = progression
    timeline = get_progression_timeline(progression, ts_data)
    result['timeline'] = timeline
    result['disclaimer'] = DISCLAIMER

    state.timeseries_result = result
    state.progression_result = progression
    return result


def run_alert_feed():
    """Generate alert feed from test predictions."""
    if not state.evaluation_results or not state.best_model_name:
        raise ValueError("Train and evaluate models first")
    pr = state.preprocess_result
    eval_res = state.evaluation_results[state.best_model_name]
    le = pr.get('label_encoder')
    class_names = list(le.classes_) if le else None
    feed = generate_alert_feed(
        eval_res['predictions'], eval_res.get('probabilities'),
        class_names)
    state.alert_feed = feed
    return feed.to_dict('records')[:200]


def generate_report():
    """Generate comprehensive report data."""
    report = {
        'title': 'Network Attack Progression Classification Report',
        'sih_id': 'SIH26153',
        'dataset': state.dataset_info,
        'preprocessing': state.preprocess_result['summary'] if state.preprocess_result else None,
        'imbalance': {
            'strategy': state.imbalance_strategy,
            'comparison': state.imbalance_comparison,
        },
        'models': {},
        'best_model': state.best_model_name,
        'explainability_available': state.shap_data is not None,
        'regression': state.regression_result,
        'progression': {
            'alerts': state.progression_result,
            'disclaimer': DISCLAIMER if state.progression_result else None,
        },
        'limitations': [
            "Models are trained on lab-generated traffic which may not reflect real-world network conditions.",
            "CIC-IDS2017 and UNSW-NB15 contain outdated attack patterns that may not represent modern threats.",
            "Class imbalance in network datasets can lead to poor recall on rare attack types.",
            "Feature engineering is based on flow-level statistics and may miss payload-based attacks.",
            "Time series analysis assumes temporal ordering which may not be preserved in all datasets.",
        ],
        'ethical_considerations': [
            "Network traffic data may contain sensitive information and must be handled with privacy safeguards.",
            "Automated blocking based on ML predictions risks false positives affecting legitimate users.",
            "Model predictions are statistical inferences, not confirmed security incidents.",
            "Regular model retraining is needed as attack patterns evolve.",
            "Human oversight is essential for critical security decisions.",
        ],
        'future_improvements': [
            "Integration with real-time network monitoring systems.",
            "Deep learning models (LSTM, Transformer) for sequence-based detection.",
            "Federated learning for privacy-preserving collaborative training.",
            "Active learning to improve minority class detection.",
            "Integration with threat intelligence feeds.",
        ],
    }

    for name, eval_res in state.evaluation_results.items():
        report['models'][name] = {
            'accuracy': eval_res['accuracy'],
            'f1_macro': eval_res['f1_macro'],
            'f1_weighted': eval_res['f1_weighted'],
            'per_class_metrics': eval_res['per_class_metrics'],
            'training_time': eval_res.get('training_time', 0),
        }

    state.report_data = report
    return report


def reset_analysis():
    """Reset all analysis state."""
    state.reset()
    return {'status': 'reset'}
