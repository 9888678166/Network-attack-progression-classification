"""
Network Attack Progression Classification - Flask Application
SIH26153 | INT395: Supervised Learning
"""
import os
import sys
import json
import time
import traceback
import io
import numpy as np
import pandas as pd

from flask import (Flask, render_template, request, jsonify, send_file,
                   send_from_directory, Response)
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.pipeline import (
    state, load_dataset, set_columns, run_preprocessing,
    run_imbalance, run_imbalance_comparison, run_training,
    run_evaluation, run_model_comparison, run_explainability,
    run_regression_analysis, run_timeseries_analysis,
    run_alert_feed, generate_report, reset_analysis
)
from ml.classification import AVAILABLE_MODELS, predict_single, get_learning_curve_data, get_validation_curve_data
from ml.explainability import get_lime_explanation, generate_plain_explanation, get_shap_force_plot_data

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
MAX_UPLOAD_MB = int(os.getenv('MAX_UPLOAD_MB', 500))
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
OUTPUT_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
MODEL_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, MODEL_FOLDER]:
    os.makedirs(folder, exist_ok=True)


# ── Custom JSON Serialization ──────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, set):
            return list(obj)
        if isinstance(obj, pd.Timestamp):
            return str(obj)
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)

app.json_encoder = NumpyEncoder


def safe_jsonify(data):
    """Safely convert data to JSON response handling numpy types."""
    cleaned = json.loads(json.dumps(data, cls=NumpyEncoder))
    return jsonify(cleaned)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ── Page Routes ────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dataset')
def dataset_page():
    return render_template('dataset.html')

@app.route('/preprocessing')
def preprocessing_page():
    return render_template('preprocessing.html')

@app.route('/training')
def training_page():
    return render_template('training.html')

@app.route('/evaluation')
def evaluation_page():
    return render_template('evaluation.html')

@app.route('/explainability')
def explainability_page():
    return render_template('explainability.html')

@app.route('/progression')
def progression_page():
    return render_template('progression.html')

@app.route('/dashboard')
def dashboard_page():
    return render_template('dashboard.html')

@app.route('/results')
def results_page():
    return render_template('results.html')


# ── API Routes ─────────────────────────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def api_upload():
    try:
        if 'file' not in request.files:
            return safe_jsonify({'error': 'No file provided'}), 400
        file = request.files['file']
        if file.filename == '':
            return safe_jsonify({'error': 'No file selected'}), 400
        if not allowed_file(file.filename):
            return safe_jsonify({'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        info = load_dataset(filepath, filename)
        return safe_jsonify({'status': 'success', 'dataset_info': info, 'filename': filename})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/dataset/preview', methods=['GET'])
def api_dataset_preview():
    try:
        if state.df is None:
            return safe_jsonify({'error': 'No dataset loaded'}), 400
        df_preview = state.df.head(100).copy()
        df_preview = df_preview.replace([np.inf, -np.inf], 'Inf')
        df_preview = df_preview.fillna('NaN')
        return safe_jsonify({
            'columns': list(df_preview.columns),
            'data': df_preview.values.tolist(),
            'total_rows': len(state.df),
            'total_cols': len(state.df.columns)
        })
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/dataset/columns', methods=['POST'])
def api_set_columns():
    try:
        data = request.get_json()
        target_col = data.get('target_col')
        timestamp_col = data.get('timestamp_col')
        if not target_col:
            return safe_jsonify({'error': 'target_col is required'}), 400
        if timestamp_col == '' or timestamp_col == 'none':
            timestamp_col = None
        result = set_columns(target_col, timestamp_col)
        return safe_jsonify({'status': 'success', 'class_distribution': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/dataset/info', methods=['GET'])
def api_dataset_info():
    try:
        info = state.dataset_info or {}
        summary = state.to_summary()
        return safe_jsonify({'dataset_info': info, 'state': summary})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/preprocess', methods=['POST'])
def api_preprocess():
    try:
        data = request.get_json() or {}
        options = {
            'outlier_method': data.get('outlier_method', 'clip'),
            'feature_selection_method': data.get('feature_selection_method', 'mutual_info'),
            'n_features': int(data.get('n_features', 50)),
            'pca': data.get('pca', False),
            'pca_components': int(data.get('pca_components', 10)),
            'correlation_threshold': float(data.get('correlation_threshold', 0.95)),
            'test_size': float(data.get('test_size', 0.15)),
            'val_size': float(data.get('val_size', 0.15)),
        }
        result = run_preprocessing(options)
        return safe_jsonify({'status': 'success', 'summary': result})
    except Exception as e:
        traceback.print_exc()
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/imbalance', methods=['POST'])
def api_imbalance():
    try:
        data = request.get_json() or {}
        strategy = data.get('strategy', 'none')
        result = run_imbalance(strategy)
        return safe_jsonify({'status': 'success', 'result': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/imbalance/compare', methods=['POST'])
def api_imbalance_compare():
    try:
        result = run_imbalance_comparison()
        return safe_jsonify({'status': 'success', 'comparison': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def api_train():
    try:
        data = request.get_json() or {}
        model_names = data.get('model_names', [])
        tune = data.get('tune', False)
        cv_folds = int(data.get('cv_folds', 3))
        if not model_names:
            return safe_jsonify({'error': 'No models selected'}), 400
        result = run_training(model_names, tune=tune, cv_folds=cv_folds)
        return safe_jsonify({'status': 'success', 'results': result, 'best_model': state.best_model_name})
    except Exception as e:
        traceback.print_exc()
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/evaluation', methods=['GET'])
def api_evaluation():
    try:
        results = run_evaluation()
        if not results:
            return safe_jsonify({'error': 'No models evaluated yet. Train models first.'}), 400
        return safe_jsonify({'results': results, 'best_model': state.best_model_name})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/evaluation/<model_name>', methods=['GET'])
def api_evaluation_model(model_name):
    try:
        result = run_evaluation(model_name)
        return safe_jsonify({'result': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/models/compare', methods=['GET'])
def api_model_compare():
    try:
        result = run_model_comparison()
        return safe_jsonify({'comparison': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/models/available', methods=['GET'])
def api_available_models():
    return safe_jsonify({'models': list(AVAILABLE_MODELS.keys())})


@app.route('/api/explainability', methods=['POST'])
def api_explainability():
    try:
        data = request.get_json() or {}
        model_name = data.get('model_name', state.best_model_name)
        instance_idx = data.get('instance_idx')
        if instance_idx is not None:
            instance_idx = int(instance_idx)
        result = run_explainability(model_name, instance_idx)
        return safe_jsonify({'status': 'success', 'result': result})
    except Exception as e:
        traceback.print_exc()
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/explain/instance', methods=['POST'])
def api_explain_instance():
    try:
        data = request.get_json() or {}
        model_name = data.get('model_name', state.best_model_name)
        instance_idx = int(data.get('instance_idx', 0))
        if not state.trained_models:
            return safe_jsonify({'error': 'No models trained'}), 400
        name = model_name or state.best_model_name
        model = state.trained_models[name][0]
        pr = state.preprocess_result
        feature_names = pr['feature_names']
        le = pr.get('label_encoder')
        class_names = list(le.classes_) if le else None

        result = {}
        # LIME
        try:
            lime_exp = get_lime_explanation(
                model, pr['X_train'][:500], pr['X_test'][instance_idx],
                feature_names, class_names)
            if lime_exp:
                lime_exp['plain_explanation'] = generate_plain_explanation(
                    lime_exp['feature_weights'], lime_exp['predicted_class'], class_names)
            result['lime'] = lime_exp
        except Exception as e:
            result['lime'] = {'error': str(e)}

        # SHAP force plot
        try:
            if state.shap_data and state.shap_data.get('shap_available'):
                shap_data = state.shap_data
                # Try to get force plot data
                force = get_shap_force_plot_data(
                    shap_data.get('shap_values'), shap_data.get('expected_value'),
                    min(instance_idx, 99), feature_names, class_names)
                result['shap_force'] = force
        except Exception as e:
            result['shap_force'] = {'error': str(e)}

        # Prediction info
        try:
            pred = model.predict(pr['X_test'][instance_idx:instance_idx+1])[0]
            pred_label = le.inverse_transform([pred])[0] if le else str(pred)
            proba = None
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(pr['X_test'][instance_idx:instance_idx+1])[0].tolist()
            result['prediction'] = {
                'predicted_class': str(pred_label),
                'probabilities': proba,
                'class_names': class_names
            }
        except Exception as e:
            result['prediction'] = {'error': str(e)}

        return safe_jsonify({'status': 'success', 'result': result})
    except Exception as e:
        traceback.print_exc()
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/regression', methods=['POST'])
def api_regression():
    try:
        data = request.get_json() or {}
        window_minutes = int(data.get('window_minutes', 5))
        result = run_regression_analysis(window_minutes)
        return safe_jsonify({'status': 'success', 'result': result})
    except Exception as e:
        traceback.print_exc()
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/timeseries', methods=['POST'])
def api_timeseries():
    try:
        data = request.get_json() or {}
        window_minutes = int(data.get('window_minutes', 5))
        result = run_timeseries_analysis(window_minutes)
        return safe_jsonify({'status': 'success', 'result': result})
    except Exception as e:
        traceback.print_exc()
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/alerts', methods=['GET'])
def api_alerts():
    try:
        result = run_alert_feed()
        return safe_jsonify({'status': 'success', 'alerts': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/report', methods=['GET'])
def api_report():
    try:
        result = generate_report()
        return safe_jsonify({'status': 'success', 'report': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/state', methods=['GET'])
def api_state():
    try:
        summary = state.to_summary()
        return safe_jsonify(summary)
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def api_reset():
    try:
        result = reset_analysis()
        return safe_jsonify(result)
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json() or {}
        features = data.get('features', {})
        if not features:
            return safe_jsonify({'error': 'No features provided'}), 400
        if not state.best_model or not state.preprocess_result:
            return safe_jsonify({'error': 'No trained model available'}), 400
        result = predict_single(
            state.best_model,
            state.preprocess_result.get('preprocessor'),
            state.preprocess_result.get('label_encoder'),
            features
        )
        return safe_jsonify({'status': 'success', 'prediction': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/learning-curve/<model_name>', methods=['GET'])
def api_learning_curve(model_name):
    try:
        if model_name not in state.trained_models:
            return safe_jsonify({'error': f'Model {model_name} not trained'}), 400
        model = state.trained_models[model_name][0]
        pr = state.preprocess_result
        X = pr['X_train'][:1000]  # Limit for fast response
        y = pr['y_train'][:1000]
        sizes, train_scores, val_scores = get_learning_curve_data(
            model, X, y, cv=2, train_sizes=[0.25, 0.5, 0.75, 1.0]
        )
        result = {
            'train_sizes': [int(s) for s in sizes],
            'train_scores_mean': [float(v) for v in np.mean(train_scores, axis=1)],
            'val_scores_mean': [float(v) for v in np.mean(val_scores, axis=1)],
        }
        return safe_jsonify({'status': 'success', 'data': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/validation-curve/<model_name>', methods=['GET'])
def api_validation_curve(model_name):
    try:
        if model_name not in state.trained_models:
            return safe_jsonify({'error': f'Model {model_name} not trained'}), 400
        model = state.trained_models[model_name][0]
        pr = state.preprocess_result
        X = pr['X_train'][:1000]
        y = pr['y_train'][:1000]
        param_map = {
            'logistic_regression': ('C', [0.01, 0.1, 1.0, 10.0]),
            'knn': ('n_neighbors', [3, 5, 7, 11]),
            'svm': ('C', [0.1, 1.0, 10.0]),
            'naive_bayes': ('var_smoothing', [1e-9, 1e-8, 1e-7, 1e-6]),
            'bagging': ('n_estimators', [5, 10, 15, 20]),
            'stacking': ('final_estimator__C', [0.1, 1.0, 10.0]),
        }
        param_name, param_range = param_map.get(
            model_name, ('max_depth', [2, 4, 6, 8, 10])
        )
        p_range, train_scores, val_scores = get_validation_curve_data(
            model, X, y, param_name, param_range, cv=2
        )
        result = {
            'param_name': param_name,
            'param_range': list(p_range),
            'train_scores_mean': [float(v) for v in np.mean(train_scores, axis=1)],
            'val_scores_mean': [float(v) for v in np.mean(val_scores, axis=1)],
        }
        return safe_jsonify({'status': 'success', 'data': result})
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


# ── Download Routes ────────────────────────────────────────────────────────

@app.route('/api/download/report', methods=['GET'])
def api_download_report():
    try:
        report = generate_report()
        pdf_path = os.path.join(OUTPUT_FOLDER, 'report.pdf')
        _generate_pdf_report(report, pdf_path)
        return send_file(pdf_path, as_attachment=True, download_name='attack_classification_report.pdf')
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/download/dataset', methods=['GET'])
def api_download_dataset():
    try:
        if state.preprocess_result is None:
            return safe_jsonify({'error': 'No preprocessed data available'}), 400
        pr = state.preprocess_result
        csv_path = os.path.join(OUTPUT_FOLDER, 'processed_dataset.csv')
        feature_names = pr.get('feature_names', [f'f{i}' for i in range(pr['X_train'].shape[1])])
        df_out = pd.DataFrame(pr['X_train'], columns=feature_names)
        df_out['target'] = pr['y_train']
        df_out.to_csv(csv_path, index=False)
        return send_file(csv_path, as_attachment=True, download_name='processed_dataset.csv')
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/download/model', methods=['GET'])
def api_download_model():
    try:
        if not state.best_model_name:
            return safe_jsonify({'error': 'No trained model available'}), 400
        import joblib
        model_path = os.path.join(MODEL_FOLDER, f'best_model_{state.best_model_name}.joblib')
        if not os.path.exists(model_path):
            joblib.dump(state.best_model, model_path)
        return send_file(model_path, as_attachment=True,
                         download_name=f'best_model_{state.best_model_name}.joblib')
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


@app.route('/api/download/alerts', methods=['GET'])
def api_download_alerts():
    try:
        if state.alert_feed is None:
            alerts = run_alert_feed()
            if isinstance(alerts, list):
                df_alerts = pd.DataFrame(alerts)
            else:
                df_alerts = state.alert_feed
        else:
            df_alerts = state.alert_feed
        csv_path = os.path.join(OUTPUT_FOLDER, 'alerts.csv')
        if isinstance(df_alerts, pd.DataFrame):
            df_alerts.to_csv(csv_path, index=False)
        else:
            pd.DataFrame(df_alerts).to_csv(csv_path, index=False)
        return send_file(csv_path, as_attachment=True, download_name='alerts.csv')
    except Exception as e:
        return safe_jsonify({'error': str(e)}), 500


# ── PDF Report Generation ─────────────────────────────────────────────────

def _generate_pdf_report(report, filepath):
    """Generate PDF report using fpdf2."""
    try:
        from fpdf import FPDF
    except ImportError:
        with open(filepath.replace('.pdf', '.txt'), 'w') as f:
            f.write(json.dumps(report, indent=2, cls=NumpyEncoder))
        return

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    W = 190  # usable width in mm (A4 = 210mm - 2*10mm margins)

    def heading(text, level=1):
        pdf.set_font('Helvetica', 'B', 16 if level == 1 else 13)
        pdf.cell(W, 10, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font('Helvetica', '', 10)

    def line(text):
        s = str(text)[:200]
        pdf.cell(W, 6, s, new_x="LMARGIN", new_y="NEXT")

    def para(text):
        s = str(text)[:300]
        pdf.multi_cell(W, 6, s)

    # Title page
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 22)
    pdf.cell(W, 15, 'Network Attack Progression', new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.cell(W, 12, 'Classification Report', new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(W, 8, 'SIH ID: SIH26153 | INT395: Supervised Learning', new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.ln(15)

    # Dataset
    heading('1. Dataset Summary')
    ds = report.get('dataset') or {}
    for key in ['shape', 'num_numerical', 'num_categorical', 'total_missing', 'duplicates']:
        line(f'{key}: {ds.get(key, "N/A")}')
    pdf.ln(5)

    # Preprocessing
    heading('2. Preprocessing Summary')
    prep = report.get('preprocessing') or {}
    for k, v in prep.items():
        line(f'{k}: {v}')
    pdf.ln(5)

    # Models
    heading('3. Model Comparison')
    best = report.get('best_model', '')
    line(f'Best Model (by Macro-F1): {best}')
    pdf.ln(3)
    for name, metrics in report.get('models', {}).items():
        marker = ' [BEST]' if name == best else ''
        pdf.set_font('Helvetica', 'B', 10)
        pdf.cell(W, 6, f'{name}{marker}', new_x="LMARGIN", new_y="NEXT")
        pdf.set_font('Helvetica', '', 9)
        acc = metrics.get('accuracy', 0)
        f1m = metrics.get('f1_macro', 0)
        f1w = metrics.get('f1_weighted', 0)
        tt = metrics.get('training_time', 0)
        line(f'  Accuracy: {acc:.4f} | Macro-F1: {f1m:.4f} | Weighted-F1: {f1w:.4f} | Time: {tt:.2f}s')
    pdf.ln(5)

    # Limitations
    pdf.add_page()
    heading('4. Limitations')
    for lim in report.get('limitations', []):
        para(f'- {lim}')
    pdf.ln(5)

    heading('5. Ethical Considerations')
    for eth in report.get('ethical_considerations', []):
        para(f'- {eth}')
    pdf.ln(5)

    heading('6. Future Improvements')
    for imp in report.get('future_improvements', []):
        para(f'- {imp}')

    pdf.output(filepath)


# ── Error Handlers ─────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return safe_jsonify({'error': f'File too large. Maximum size is {MAX_UPLOAD_MB}MB'}), 413

@app.errorhandler(404)
def not_found(e):
    return render_template('index.html'), 404

@app.errorhandler(500)
def server_error(e):
    return safe_jsonify({'error': 'Internal server error'}), 500


# ── CORS Headers ───────────────────────────────────────────────────────────

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  Network Attack Progression Classification")
    print("  SIH26153 | INT395: Supervised Learning")
    print("=" * 60)
    print(f"  Upload folder: {UPLOAD_FOLDER}")
    print(f"  Max upload: {MAX_UPLOAD_MB} MB")
    print("  Starting server at http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
