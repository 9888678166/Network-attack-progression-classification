# Network Attack Progression Classification (SIH26153)

**Problem Statement ID:** SIH26153  
A Machine Learning application for classifying network traffic, identifying multi-stage cyber attack progression, handling class imbalance, providing explainable AI (XAI) insights via SHAP and LIME, and exporting analytical reports. It includes a full Flask interface and a Streamlit dashboard for deployment on Streamlit Community Cloud.

---

## Features Overview

- **Multi-Stage Attack Classification:** Classifies benign traffic and attack progression stages using ensemble and gradient-boosted machine learning models (Scikit-Learn, XGBoost).
- **Class Imbalance Handling:** Supports resampling strategies via `imbalanced-learn` (e.g., SMOTE) for skewed intrusion detection datasets.
- **Explainable AI (XAI):** Global and local model interpretability powered by **SHAP** and **LIME** so security analysts can inspect key network flow features driving predictions.
- **Interactive Analytics & Visualizations:** Generates interactive charts with **Plotly** alongside static diagnostic plots using **Matplotlib** and **Seaborn**.
- **Custom & Benchmark Dataset Support:** Works with the CIC-IDS2017 benchmark dataset or custom uploaded CSV network flow logs (up to the configured `MAX_UPLOAD_MB` limit).
- **Report Export:** Generates structured downloadable summaries and PDF reports (`fpdf2`) as well as spreadsheet exports (`openpyxl`).
- **REST & Web UI:** Built with Flask and Flask-CORS, ready for local development or production WSGI deployment via Gunicorn.

---

## Tech Stack

- **Web Frameworks:** Streamlit, Flask, Flask-CORS, Gunicorn, python-dotenv
- **Data Processing & Statistics:** pandas, NumPy, statsmodels, openpyxl
- **Machine Learning & Resampling:** scikit-learn, XGBoost, imbalanced-learn, joblib
- **Explainable AI (XAI):** SHAP, LIME
- **Visualization & Reporting:** Plotly, Matplotlib, Seaborn, fpdf2

---

## Run the Streamlit Dashboard

The Streamlit entry point provides dataset upload, target and timestamp selection, preprocessing, model training, evaluation, and prediction downloads. The original Flask application remains available separately; its explainability, progression analysis, and report screens have not yet been ported to Streamlit. The root `requirements.txt` contains the Streamlit deployment dependencies; `requirements-flask.txt` retains the full dependency set for the Flask application.

1. Install the Streamlit dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Streamlit from the project root:
   ```bash
   streamlit run streamlit_app.py
   ```

### Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository that Streamlit Community Cloud can access.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and choose **Create app**.
3. Select the repository and branch, and set **Main file path** to `streamlit_app.py`.
4. Choose **Deploy**. Streamlit installs dependencies from `requirements.txt`.
5. Once the app is live, upload a labeled CSV or XLSX dataset in the sidebar to run the workflow.

The uploaded datasets and analysis state are held in the running app session; do not treat the hosted app's local filesystem as permanent storage.

## Installation Instructions (Flask)

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd network-attack-progression
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements-flask.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and update values (especially `SECRET_KEY`) as needed:
   - **Windows (PowerShell):**
     ```powershell
     Copy-Item .env.example .env
     ```
   - **macOS / Linux:**
     ```bash
     cp .env.example .env
     ```

5. **Run the application:**
   ```bash
   python app.py
   ```
   For production deployments with Gunicorn (Linux/macOS):
   ```bash
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```

---

## Dataset Instructions

This application is designed around the **CIC-IDS2017** Intrusion Detection Evaluation Dataset and also supports custom CSV uploads.

### Option 1: CIC-IDS2017 Dataset
1. Download the official CIC-IDS2017 dataset from the Canadian Institute for Cybersecurity:  
   https://www.unb.ca/cic/datasets/ids-2017.html  
   *(Alternatively, pre-processed CSV mirrors of CIC-IDS2017 are available on Kaggle.)*
2. Place the downloaded `.csv` files in a local folder or upload them directly through the web application's upload interface.

### Option 2: Custom CSV Upload
- Upload any formatted network flow CSV containing numeric flow features (and an optional label column for training/evaluation) via the web dashboard, respecting the `MAX_UPLOAD_MB` configuration (default: `500` MB).

---

## Usage Guide

1. Start the Flask server with `python app.py` and open the displayed local URL (typically `http://127.0.0.1:5000`) in your browser.
2. **Upload / Select Data:** Load a CIC-IDS2017 CSV slice or upload your own network flow CSV into `uploads/`.
3. **Preprocess & Train:** Clean missing/infinite values, encode attack progression labels, balance classes if desired, and train or load saved models stored in `models/`.
4. **Classify & Inspect:** Run predictions on incoming flow records to identify attack stages and progression patterns.
5. **Explain & Export:** Review SHAP/LIME feature attributions and interactive Plotly dashboards, then export results and PDF reports to `outputs/`.

---

## Project Structure

```text
network-attack-progression/
├── .env.example          # Sample environment configuration
├── README.md             # Project documentation
├── requirements.txt      # Streamlit deployment dependencies
├── requirements-flask.txt # Full Flask application dependencies
├── app.py                # Flask application entry point
├── streamlit_app.py      # Streamlit application entry point
├── ml/                   # Machine learning pipeline & XAI modules
│   └── __init__.py
├── models/               # Serialized trained models & scalers
├── outputs/              # Generated plots, predictions, and PDF reports
├── static/               # Frontend static assets
│   ├── css/
│   ├── images/
│   └── js/
├── templates/            # Flask HTML templates
└── uploads/              # Uploaded dataset CSV files
```

---

## License

This project is licensed under the **MIT License**. See the `LICENSE` file for details (or include the standard MIT license header when distributing).
