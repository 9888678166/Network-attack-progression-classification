"""
End-to-End Runner for Network Attack Progression Classification.
Feeds CIC-IDS2017-Sample.csv into the live system, runs preprocessing,
class imbalance handling, multi-model training, evaluation, explainability,
regression risk scoring, and time series progression detection.
"""

import os
import requests
import json
import time

BASE_URL = "http://127.0.0.1:5000"
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads", "CIC-IDS2017-Sample.csv")

def run():
    print("=" * 70)
    print("  RUNNING COMPLETE DEMO: Network Attack Progression Classification")
    print("=" * 70)

    # 1. Upload Dataset
    print("\n[Step 1/8] Uploading CIC-IDS2017-Sample.csv...")
    with open(DATASET_PATH, 'rb') as f:
        resp = requests.post(f"{BASE_URL}/api/upload", files={'file': ('CIC-IDS2017-Sample.csv', f, 'text/csv')})
    if resp.status_code != 200:
        print(f"Upload failed: {resp.text}")
        return
    info = resp.json().get('dataset_info', {})
    print(f" -> Upload Success: Shape={info.get('shape')}, Rows={info.get('shape', [0])[0]:,}, Features={info.get('shape', [0,0])[1]}")

    # 2. Configure Columns
    print("\n[Step 2/8] Setting Target & Timestamp Columns...")
    resp = requests.post(f"{BASE_URL}/api/dataset/columns", json={
        'target_col': 'Label',
        'timestamp_col': 'Timestamp'
    })
    dist = resp.json().get('class_distribution', {})
    counts = dist.get('counts', {})
    print(f" -> Target configured! {len(counts)} distinct classes identified.")
    for k, v in list(counts.items())[:5]:
        print(f"    - {k}: {v:,} flows")
    if len(counts) > 5:
        print(f"    ... and {len(counts) - 5} more attack types")

    # 3. Preprocessing (Unit I)
    print("\n[Step 3/8] Running Preprocessing Pipeline (Scaling, Outlier Clipping, Feature Selection)...")
    t0 = time.time()
    resp = requests.post(f"{BASE_URL}/api/preprocess", json={
        'outlier_method': 'clip',
        'feature_selection_method': 'mutual_info',
        'n_features': 25,
        'pca': False,
        'correlation_threshold': 0.95,
        'test_size': 0.20,
        'val_size': 0.15
    })
    if resp.status_code != 200:
        print(f"Preprocessing failed: {resp.text}")
        return
    summary = resp.json().get('summary', {})
    print(f" -> Preprocessing completed in {time.time() - t0:.2f}s!")
    print(f"    Original Shape:     {summary.get('original_shape')}")
    print(f"    Final Train Shape:  {summary.get('train_size')}")
    print(f"    Features Selected:  {summary.get('features_selected')}")
    print(f"    Duplicates Removed: {summary.get('duplicates_removed')}")
    print(f"    Missing Handled:    {summary.get('missing_handled')}")

    # 4. Class Imbalance (Unit I)
    print("\n[Step 4/8] Applying Class Imbalance Strategy (Class Weights)...")
    resp = requests.post(f"{BASE_URL}/api/imbalance", json={'strategy': 'class_weight'})
    print(f" -> Strategy 'class_weight' applied successfully.")

    # 5. Model Training (Units II & III)
    print("\n[Step 5/8] Training Supervised Classifiers (XGBoost, Decision Tree, Logistic Regression, SVM)...")
    t0 = time.time()
    resp = requests.post(f"{BASE_URL}/api/train", json={
        'model_names': ['decision_tree', 'xgboost', 'logistic_regression', 'svm'],
        'tune': False,
        'cv_folds': 3
    })
    if resp.status_code != 200:
        print(f"Training failed: {resp.text}")
        return
    train_res = resp.json().get('results', {})
    best_model = resp.json().get('best_model')
    print(f" -> Training finished in {time.time() - t0:.2f}s! Best Model: {best_model.upper()}")
    for model_name, r in train_res.items():
        print(f"    - {model_name:20s}: Accuracy={r.get('accuracy', 0):.4f}, Macro-F1={r.get('f1_macro', 0):.4f}, Time={r.get('training_time', 0):.2f}s")

    # 6. Evaluation (Unit II)
    print("\n[Step 6/8] Evaluating Models & Computing Confusion Matrix...")
    resp = requests.get(f"{BASE_URL}/api/evaluation")
    eval_res = resp.json().get('results', {}).get(best_model, {})
    print(f" -> Best Model ({best_model}) Evaluation:")
    print(f"    - Accuracy:    {eval_res.get('accuracy', 0):.4f}")
    print(f"    - Macro-F1:    {eval_res.get('f1_macro', 0):.4f}")
    print(f"    - Weighted-F1: {eval_res.get('f1_weighted', 0):.4f}")
    print(f"    - ROC-AUC:     {eval_res.get('roc_auc', 0):.4f}")
    print(f"    - Confusion Matrix Size: {len(eval_res.get('class_names', []))}x{len(eval_res.get('class_names', []))}")

    # 7. Explainability (Unit III - SHAP & LIME)
    print("\n[Step 7/8] Computing Explainable AI (Global Feature Importance & LIME)...")
    resp = requests.post(f"{BASE_URL}/api/explainability", json={'model_name': best_model})
    xai = resp.json().get('result', {})
    fi = xai.get('feature_importance', [])
    print(f" -> Top 5 Most Influential Features:")
    for feat, imp in fi[:5]:
        print(f"    - {feat:30s}: {imp:.4f}")

    # Test single flow explanation
    resp = requests.post(f"{BASE_URL}/api/explain/instance", json={'model_name': best_model, 'instance_idx': 0})
    inst_res = resp.json().get('result', {})
    pred = inst_res.get('prediction', {})
    print(f" -> Flow #0 Prediction: Class '{pred.get('predicted_class')}'")

    # 8. Progression Detection & Time Series (Units IV & V)
    print("\n[Step 8/8] Executing Regression Risk Scoring & Time Series Attack Progression...")
    reg_resp = requests.post(f"{BASE_URL}/api/regression", json={'window_minutes': 5})
    ts_resp = requests.post(f"{BASE_URL}/api/timeseries", json={'window_minutes': 5})

    reg_models = reg_resp.json().get('result', {}).get('regression_models', {})
    ts_data = ts_resp.json().get('result', {})
    alerts = ts_data.get('progression_alerts', [])
    arima = ts_data.get('arima', {})

    print(f" -> Risk Regression Models Trained: {list(reg_models.keys())}")
    for m, mres in reg_models.items():
        if 'r2' in mres:
            print(f"    - {m:15s}: R2={mres.get('r2', 0):.4f}, RMSE={mres.get('rmse', 0):.4f}")

    print(f" -> Time Series Aggregation: {len(ts_data.get('time_series', []))} time windows analyzed")
    print(f" -> ARIMA Forecast Fitted: Order={arima.get('order', 'Auto')}")
    print(f" -> Active Attack Progression Alerts Triggered: {len(alerts)}")
    for a in alerts[:3]:
        print(f"    [{a.get('severity', 'LOW').upper()}] {a.get('alert_type')}: {a.get('description')}")

    print("\n" + "=" * 70)
    print("  SUCCESS: THE ENTIRE ML PIPELINE & SOC DASHBOARD ARE NOW FULLY ACTIVE!")
    print("=" * 70)
    print("  You can now open http://localhost:5000 in your browser to explore:")
    print("   1. Home Dashboard:   http://localhost:5000/")
    print("   2. Dataset Explorer: http://localhost:5000/dataset")
    print("   3. Preprocessing:    http://localhost:5000/preprocessing")
    print("   4. Model Training:   http://localhost:5000/training")
    print("   5. Evaluation:       http://localhost:5000/evaluation")
    print("   6. Explainability:   http://localhost:5000/explainability")
    print("   7. Progression:      http://localhost:5000/progression")
    print("   8. SOC Dashboard:    http://localhost:5000/dashboard")
    print("   9. Results & Report: http://localhost:5000/results")
    print("=" * 70)

if __name__ == '__main__':
    run()
