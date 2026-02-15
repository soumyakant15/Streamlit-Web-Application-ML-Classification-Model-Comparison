"""
Streamlit Web Application – ML Classification Model Comparison
Dataset: Breast Cancer Wisconsin (Diagnostic)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

from model.train_models import (
    load_dataset,
    prepare_data,
    MODEL_CONFIGS,
    evaluate_on_uploaded_data,
    train_and_evaluate_all,
)

# Page config
st.set_page_config(page_title="ML Model Comparison", layout="wide")

# ---------------------------------------------------------------------------
# Train models (cached so it only runs once)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Training models...")
def get_trained_models():
    df, target_names = load_dataset()
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    results = train_and_evaluate_all(X_train, X_test, y_train, y_test)
    return results, X_train, X_test, y_train, y_test, scaler, df, target_names


results, X_train, X_test, y_train, y_test, scaler, df, target_names = get_trained_models()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("ML Assignment 2")
st.sidebar.write("BITS Pilani — M.Tech AIML")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Page",
    ["Home", "Model Analysis", "Model Comparison", "Upload Test Data"],
)

st.sidebar.markdown("---")
st.sidebar.write(f"**Dataset:** Breast Cancer Wisconsin")
st.sidebar.write(f"**Instances:** {len(df)}")
st.sidebar.write(f"**Features:** {df.shape[1] - 1}")

# ---------------------------------------------------------------------------
# Helper: confusion matrix plot
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Malignant", "Benign"],
        yticklabels=["Malignant", "Benign"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ===================================================================
# PAGE: Home
# ===================================================================
if page == "Home":
    st.title("ML Classification Model Comparison")
    st.write("Breast Cancer Wisconsin (Diagnostic) Dataset — comparing 6 ML models")

    st.header("Problem Statement")
    st.write(
        "Classify breast tumours as **Malignant (0)** or **Benign (1)** using 30 "
        "numeric features computed from digitised images of fine-needle aspirate (FNA) "
        "of breast masses. We implement 6 classification models and compare their performance."
    )

    st.header("Dataset Description")
    st.write(f"- **Source:** UCI ML Repository / sklearn")
    st.write(f"- **Instances:** {len(df)}")
    st.write(f"- **Features:** {df.shape[1] - 1} numeric features")
    st.write(f"- **Target:** 0 = Malignant, 1 = Benign")
    st.write(f"- **Class split:** 212 Malignant, 357 Benign")

    st.subheader("Sample Data")
    st.dataframe(df.head(10))

    st.subheader("Class Distribution")
    fig, ax = plt.subplots(figsize=(4, 3))
    counts = df["target"].value_counts().sort_index()
    ax.bar(["Malignant (0)", "Benign (1)"], counts.values, color=["salmon", "skyblue"])
    ax.set_ylabel("Count")
    ax.set_title("Target Distribution")
    fig.tight_layout()
    st.pyplot(fig)


# ===================================================================
# PAGE: Model Analysis
# ===================================================================
elif page == "Model Analysis":
    st.title("Individual Model Analysis")

    model_name = st.selectbox("Select Model", list(MODEL_CONFIGS.keys()))

    res = results[model_name]
    metrics = res["metrics"]

    # Show metrics using built-in st.metric
    st.subheader("Evaluation Metrics")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", metrics["Accuracy"])
    c2.metric("AUC", metrics["AUC"])
    c3.metric("Precision", metrics["Precision"])
    c4.metric("Recall", metrics["Recall"])
    c5.metric("F1 Score", metrics["F1 Score"])
    c6.metric("MCC", metrics["MCC"])

    st.markdown("---")

    # Confusion matrix and classification report side by side
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion Matrix")
        fig = plot_confusion_matrix(res["confusion_matrix"], title=model_name)
        st.pyplot(fig)

    with col2:
        st.subheader("Classification Report")
        st.text(res["classification_report"])


# ===================================================================
# PAGE: Model Comparison
# ===================================================================
elif page == "Model Comparison":
    st.title("Model Comparison")

    # Build comparison table
    comparison_data = {name: res["metrics"] for name, res in results.items()}
    comparison_df = pd.DataFrame(comparison_data).T
    comparison_df.index.name = "Model"

    st.subheader("Metrics Table")
    st.dataframe(comparison_df)

    # Simple bar chart
    st.subheader("Bar Chart")
    metric_choice = st.selectbox("Select metric", list(comparison_df.columns))

    fig, ax = plt.subplots(figsize=(8, 4))
    models = comparison_df.index.tolist()
    values = comparison_df[metric_choice].values
    ax.bar(models, values, color="steelblue")
    ax.set_ylabel(metric_choice)
    ax.set_title(f"{metric_choice} by Model")
    ax.set_ylim(min(values) - 0.05, min(max(values) + 0.05, 1.01))
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    st.pyplot(fig)


# ===================================================================
# PAGE: Upload Test Data
# ===================================================================
elif page == "Upload Test Data":
    st.title("Upload Test Data")

    st.write(
        "Upload a CSV with the same 30 features as the Breast Cancer dataset "
        "plus a `target` column (0 = Malignant, 1 = Benign). "
        "Features will be scaled automatically."
    )

    # Provide sample CSV download
    original_features = scaler.inverse_transform(X_test)
    sample_csv = pd.DataFrame(original_features, columns=X_test.columns)
    sample_csv["target"] = y_test.values
    st.download_button(
        "Download sample test CSV",
        data=sample_csv.to_csv(index=False).encode(),
        file_name="sample_test_data.csv",
        mime="text/csv",
    )

    st.markdown("---")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {uploaded_df.shape[0]} rows, {uploaded_df.shape[1]} columns")
            st.dataframe(uploaded_df.head())

            if "target" not in uploaded_df.columns:
                st.error("CSV must contain a `target` column.")
            else:
                expected_cols = list(X_test.columns)
                feature_cols = [c for c in uploaded_df.columns if c != "target"]

                if set(feature_cols) != set(expected_cols):
                    st.error("Feature columns do not match the expected dataset features.")
                else:
                    X_up = uploaded_df[expected_cols]
                    y_up = uploaded_df["target"]
                    X_up_scaled = pd.DataFrame(scaler.transform(X_up), columns=expected_cols)

                    model_choice = st.selectbox("Select model", list(MODEL_CONFIGS.keys()))

                    if st.button("Evaluate"):
                        trained_model = results[model_choice]["model"]
                        metrics, cm, report, y_pred = evaluate_on_uploaded_data(
                            trained_model, X_up_scaled, y_up
                        )

                        st.subheader(f"Results — {model_choice}")

                        c1, c2, c3, c4, c5, c6 = st.columns(6)
                        c1.metric("Accuracy", metrics["Accuracy"])
                        c2.metric("AUC", metrics["AUC"])
                        c3.metric("Precision", metrics["Precision"])
                        c4.metric("Recall", metrics["Recall"])
                        c5.metric("F1 Score", metrics["F1 Score"])
                        c6.metric("MCC", metrics["MCC"])

                        st.markdown("---")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.subheader("Confusion Matrix")
                            fig = plot_confusion_matrix(cm, title=model_choice)
                            st.pyplot(fig)
                        with col2:
                            st.subheader("Classification Report")
                            st.text(report)

        except Exception as e:
            st.error(f"Error: {e}")
