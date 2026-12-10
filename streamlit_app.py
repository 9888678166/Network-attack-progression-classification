"""Streamlit entry point for the network attack classification workflow."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ml.classification import AVAILABLE_MODELS, train_model
from ml.evaluation import evaluate_model
from ml.preprocessing import preprocess_dataset, validate_upload


st.set_page_config(
    page_title="Network Attack Progression",
    page_icon="🛡️",
    layout="wide",
)

st.title("Network Attack Progression Classification")
st.caption(
    "Upload labeled network-flow data, preprocess it, train classifiers, "
    "and review their evaluation metrics."
)


def reset_analysis() -> None:
    for key in (
        "preprocessed",
        "preprocess_signature",
        "evaluations",
        "models",
        "training_failures",
    ):
        st.session_state.pop(key, None)


uploaded_file = st.sidebar.file_uploader(
    "Upload a labeled dataset",
    type=["csv", "xlsx"],
    help="The target column should contain the known traffic or attack label.",
)

if st.sidebar.button("Reset analysis"):
    reset_analysis()
    st.rerun()

if uploaded_file is not None:
    upload_signature = (
        uploaded_file.name,
        uploaded_file.size,
        getattr(uploaded_file, "file_id", None),
    )
    if st.session_state.get("dataset_name") != upload_signature:
        reset_analysis()
        st.session_state.pop("dataset", None)
        st.session_state.pop("dataset_name", None)
        dataset, error = validate_upload(uploaded_file)
        if error:
            st.sidebar.error(error)
        elif dataset is not None:
            dataset.columns = dataset.columns.astype(str).str.strip()
            st.session_state["dataset"] = dataset
            st.session_state["dataset_name"] = upload_signature
            st.sidebar.success(f"Loaded {uploaded_file.name}")

dataset = st.session_state.get("dataset")
if dataset is None:
    st.info("Upload a CSV or XLSX file in the sidebar to get started.")
    st.stop()

st.subheader("Dataset")
metric_columns = st.columns(3)
metric_columns[0].metric("Rows", f"{len(dataset):,}")
metric_columns[1].metric("Columns", f"{len(dataset.columns):,}")
metric_columns[2].metric("Duplicate rows", f"{int(dataset.duplicated().sum()):,}")
st.dataframe(dataset.head(20), use_container_width=True)

target_col = st.selectbox("Target / label column", options=list(dataset.columns))
timestamp_options = ["None"] + [column for column in dataset.columns if column != target_col]
timestamp_col_choice = st.selectbox(
    "Timestamp column (optional)",
    options=timestamp_options,
    help="If provided, rows are split in time order and the timestamp is excluded from features.",
)
timestamp_col = None if timestamp_col_choice == "None" else timestamp_col_choice

with st.expander("Preprocessing options"):
    feature_selection = st.selectbox(
        "Feature selection",
        options=["mutual_info", "select_k_best", "tree", "select_from_model", "none"],
        index=0,
    )
    max_features = st.number_input(
        "Maximum selected features",
        min_value=1,
        max_value=max(1, len(dataset.columns) - 1),
        value=min(25, max(1, len(dataset.columns) - 1)),
        disabled=feature_selection == "none",
    )
    test_size = st.slider("Test split", min_value=0.1, max_value=0.3, value=0.15, step=0.05)
    val_size = st.slider("Validation split", min_value=0.1, max_value=0.3, value=0.15, step=0.05)

preprocess_signature = (
    st.session_state["dataset_name"],
    target_col,
    timestamp_col,
    feature_selection,
    int(max_features),
    test_size,
    val_size,
)
if (
    st.session_state.get("preprocessed") is not None
    and st.session_state.get("preprocess_signature") != preprocess_signature
):
    for key in (
        "preprocessed",
        "preprocess_signature",
        "evaluations",
        "models",
        "training_failures",
    ):
        st.session_state.pop(key, None)

if st.button("Preprocess dataset", type="primary"):
    if test_size + val_size >= 1:
        st.error("The test and validation splits must total less than 1.")
    else:
        options = {
            "outlier_method": "clip",
            "feature_selection_method": feature_selection,
            "n_features": int(max_features),
            "test_size": test_size,
            "val_size": val_size,
            "time_aware_split": timestamp_col is not None,
        }
        try:
            with st.spinner("Preprocessing data..."):
                st.session_state["preprocessed"] = preprocess_dataset(
                    dataset,
                    target_col,
                    timestamp_col,
                    options,
                )
            st.session_state["preprocess_signature"] = preprocess_signature
            for key in ("evaluations", "models", "training_failures"):
                st.session_state.pop(key, None)
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Could not preprocess this dataset: {exc}")

processed = st.session_state.get("preprocessed")
if processed is None:
    st.stop()

summary = processed["summary"]
st.subheader("Preprocessing summary")
summary_columns = st.columns(4)
summary_columns[0].metric("Training rows", f"{summary['train_size']:,}")
summary_columns[1].metric("Validation rows", f"{summary['val_size']:,}")
summary_columns[2].metric("Test rows", f"{summary['test_size']:,}")
summary_columns[3].metric("Features selected", f"{summary['features_selected']:,}")
st.write(f"Detected **{summary['n_classes']} classes**.")
if summary.get("warnings"):
    for warning in summary["warnings"]:
        st.warning(warning)

model_names = sorted(AVAILABLE_MODELS)
default_models = [
    name for name in ("decision_tree", "logistic_regression") if name in model_names
]
selected_models = st.multiselect(
    "Models to train",
    options=model_names,
    default=default_models or model_names[:1],
)

if st.button("Train and evaluate", disabled=not selected_models):
    models = {}
    evaluations = {}
    failures = {}
    with st.spinner("Training and evaluating selected models..."):
        for name in selected_models:
            try:
                model, training_time = train_model(
                    processed["X_train"],
                    processed["y_train"],
                    name,
                )
                result = evaluate_model(
                    model,
                    processed["X_test"],
                    processed["y_test"],
                    processed.get("label_encoder"),
                )
                result["training_time"] = training_time
                models[name] = model
                evaluations[name] = result
            except (ValueError, TypeError, RuntimeError) as exc:
                failures[name] = str(exc)
    st.session_state["models"] = models
    st.session_state["evaluations"] = evaluations
    st.session_state["training_failures"] = failures

for name, error in st.session_state.get("training_failures", {}).items():
    st.warning(f"{name} could not be trained: {error}")

evaluations = st.session_state.get("evaluations", {})
if evaluations:
    comparison = pd.DataFrame(
        [
            {
                "Model": name,
                "Accuracy": result["accuracy"],
                "Macro F1": result["f1_macro"],
                "Weighted F1": result["f1_weighted"],
                "ROC AUC": result["roc_auc"],
                "Training time (s)": result["training_time"],
            }
            for name, result in evaluations.items()
        ]
    ).sort_values("Macro F1", ascending=False)
    st.subheader("Model comparison")
    st.dataframe(comparison, hide_index=True, use_container_width=True)

    best_name = str(comparison.iloc[0]["Model"])
    best_result = evaluations[best_name]
    st.subheader(f"Best model: {best_name}")
    class_names = best_result["class_names"]
    confusion = pd.DataFrame(
        best_result["confusion_matrix"],
        index=pd.Index(class_names, name="Actual"),
        columns=pd.Index(class_names, name="Predicted"),
    )
    st.caption("Confusion matrix")
    st.dataframe(confusion, use_container_width=True)
    st.caption("Per-class metrics")
    st.dataframe(
        pd.DataFrame(best_result["per_class_metrics"]),
        hide_index=True,
        use_container_width=True,
    )

    label_encoder = processed.get("label_encoder")
    y_true = label_encoder.inverse_transform(processed["y_test"])
    y_pred = label_encoder.inverse_transform(best_result["predictions"])
    predictions = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
    st.download_button(
        "Download test predictions (CSV)",
        data=predictions.to_csv(index=False).encode("utf-8"),
        file_name="network_attack_predictions.csv",
        mime="text/csv",
    )
