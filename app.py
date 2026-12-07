
"""Professional Streamlit interface for Sentiment Analysis NLP."""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import load_model, predict_sentiment

st.set_page_config(
    page_title="Sentiment AI | NLP Dashboard",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    h1, h2, h3 {
        color: #F1F5F9 !important;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #38BDF8;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .metric-card {
        background: #172235;
        border: 1px solid #293B53;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
    }

    .metric-label {
        color: #94A3B8;
        font-size: 14px;
    }

    .metric-value {
        color: #38BDF8;
        font-size: 27px;
        font-weight: bold;
    }

    .result-card {
        background: #172235;
        border: 1px solid #293B53;
        border-radius: 12px;
        padding: 22px;
        margin-top: 15px;
    }

    div.stButton > button[kind="primary"] {
        background-color: #0284C7;
        border: none;
        border-radius: 8px;
        color: white;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #0369A1;
    }

    [data-testid="stMetric"] {
        background: #172235;
        border: 1px solid #293B53;
        padding: 15px;
        border-radius: 10px;
    }

    /* FORCE DARK TEXT AREA */
[data-testid="stTextArea"] textarea {
    background-color: #172235 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 10px !important;
    caret-color: #38BDF8 !important;
    opacity: 1 !important;
}

/* Placeholder */
[data-testid="stTextArea"] textarea::placeholder {
    color: #A8B8CC !important;
    -webkit-text-fill-color: #A8B8CC !important;
    opacity: 1 !important;
}

/* Focus */
[data-testid="stTextArea"] textarea:focus {
    background-color: #172235 !important;
    border: 1px solid #38BDF8 !important;
    box-shadow: 0 0 0 1px #38BDF8 !important;
}

/* Label */
[data-testid="stTextArea"] label {
    color: #E2E8F0 !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    return load_model()

try:
    model = get_model()
except Exception as exc:
    st.error("No trained model is available.")
    st.exception(exc)
    st.stop()

# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 💬 Sentiment AI")
    st.caption("Machine Learning & NLP Platform")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Overview",
            "🔍 Sentiment Analyzer",
            "📂 Batch Prediction",
            "📊 Model Evaluation"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### 🤖 Active Model")
    st.success("Logistic Regression")

    st.caption("TF-IDF + Machine Learning")
    st.caption("Project: Sentiment Analysis NLP")

# --------------------------------------------------
# 5. PAGE HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Sentiment Analysis Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">An intelligent platform for analyzing '
    'English text using Natural Language Processing.</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# 6. OVERVIEW
# --------------------------------------------------

if page == "🏠 Overview":

    st.subheader("Project Overview")

    st.write(
        "This application uses Natural Language Processing "
        "and Machine Learning to classify text into positive "
        "or negative sentiment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Classification", "Binary")

    with col2:
        st.metric("Feature Extraction", "TF-IDF")

    with col3:
        st.metric("Selected Model", "Logistic Regression")

    st.divider()

    st.subheader("Platform Capabilities")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🔍 Single Prediction")
        st.write("Analyze an individual review and identify its sentiment.")

        st.markdown("### 📊 Model Evaluation")
        st.write("Explore model performance and classification errors.")

    with c2:
        st.markdown("### 📂 Batch Prediction")
        st.write("Analyze multiple reviews using a CSV file.")

        st.markdown("### 📈 Machine Learning")
        st.write("Use a trained Logistic Regression model with TF-IDF.")

# --------------------------------------------------
# 7. SINGLE TEXT PREDICTION
# --------------------------------------------------

elif page == "🔍 Sentiment Analyzer":

    st.subheader("Analyze Individual Text")

    st.write("Enter an English review or comment below.")

    text = st.text_area(
        "Your text",
        height=180,
        placeholder="Example: I really enjoyed this product. "
                    "The quality is excellent!"
    )

    if st.button("🚀 Analyze Sentiment", type="primary"):

        if not text.strip():
            st.warning("Please enter some text.")

        else:
            try:
                label, scores = predict_sentiment(text, model)

                st.divider()
                st.subheader("Analysis Results")

                normalized_label = str(label).strip().lower()

                if normalized_label == "positive":
                    st.success("😊 POSITIVE SENTIMENT")
                elif normalized_label == "negative":
                    st.error("☹️ NEGATIVE SENTIMENT")
                else:
                    st.info(f"Predicted sentiment: {label}")

                if scores:
                    st.markdown("#### Model Scores")
                    st.bar_chart(pd.Series(scores, name="Score"))

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

# --------------------------------------------------
# 8. BATCH PREDICTION
# --------------------------------------------------

elif page == "📂 Batch Prediction":

    st.subheader("Batch Sentiment Analysis")

    st.write(
        "Upload a CSV file containing a column named `text`."
    )

    uploaded = st.file_uploader(
        "Choose your CSV file",
        type=["csv"]
    )

    if uploaded:

        try:
            df = pd.read_csv(uploaded)

            if "text" not in df.columns:
                st.error("Your CSV must contain a 'text' column.")

            else:
                df["predicted_sentiment"] = model.predict(
                    df["text"].fillna("").astype(str)
                )

                total = len(df)
                positive = (
                    df["predicted_sentiment"]
                    .astype(str).str.lower() == "positive"
                ).sum()
                negative = total - positive

                st.success("Analysis completed successfully!")

                c1, c2, c3 = st.columns(3)

                c1.metric("Total Reviews", total)
                c2.metric("Positive Reviews", int(positive))
                c3.metric("Negative Reviews", int(negative))

                st.divider()

                st.subheader("Sentiment Distribution")

                distribution = pd.Series({
                    "Positive": positive,
                    "Negative": negative
                })

                st.bar_chart(distribution)

                st.subheader("Prediction Results")
                st.dataframe(df, use_container_width=True)

                st.download_button(
                    "⬇️ Download Predictions",
                    df.to_csv(index=False).encode("utf-8"),
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )

        except Exception as exc:
            st.error(f"Could not process the CSV: {exc}")

# --------------------------------------------------
# 9. MODEL EVALUATION
# --------------------------------------------------


elif page == "📊 Model Evaluation":

    import matplotlib.pyplot as plt
    import seaborn as sns

    st.subheader("Model Performance Evaluation")

    # Load saved evaluation results
    results_path = ROOT / "results"

    comparison_path = results_path / "model_comparison.csv"
    best_model_path = results_path / "best_model.txt"

    if comparison_path.exists():

        metrics_df = pd.read_csv(comparison_path)

        best_model_name = best_model_path.read_text(
            encoding="utf-8"
        ).strip()

        st.markdown(
            "Compare the performance of the three "
            "machine learning models."
        )

        # Model selection
        model_options = metrics_df["model"].tolist()

        default_index = (
            model_options.index(best_model_name)
            if best_model_name in model_options else 0
        )

        selected_model = st.selectbox(
            "Select a model",
            model_options,
            index=default_index,
            format_func=lambda x: x.replace("_", " ").title()
        )

        selected_metrics = metrics_df[
            metrics_df["model"] == selected_model
        ].iloc[0]

        # Performance metrics
        st.markdown("### Performance Metrics")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{selected_metrics['accuracy']:.2%}")
        c2.metric("Precision", f"{selected_metrics['precision_weighted']:.2%}")
        c3.metric("Recall", f"{selected_metrics['recall_weighted']:.2%}")
        c4.metric("F1-Score", f"{selected_metrics['f1_weighted']:.2%}")

        st.divider()

        # Model comparison
        st.markdown("### Model Comparison")

        chart_data = metrics_df.set_index("model")[
            [
                "accuracy",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted"
            ]
        ]

        chart_data.columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ]

        st.bar_chart(
    chart_data,
    horizontal=True,
    x_label="Performance score",
    y_label="Model",
    stack=False
)

        st.dataframe(
            metrics_df.style.format({
                "accuracy": "{:.2%}",
                "precision_weighted": "{:.2%}",
                "recall_weighted": "{:.2%}",
                "f1_weighted": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Confusion matrix
        st.markdown("### Confusion Matrix")

        cm_path = results_path / f"{selected_model}_confusion_matrix.csv"

        if cm_path.exists():

            cm_df = pd.read_csv(cm_path, index_col=0)

            fig, ax = plt.subplots(figsize=(7, 5))

            sns.heatmap(
                cm_df,
                annot=True,
                fmt="d",
                cmap="Blues",
                linewidths=1,
                linecolor="white",
                cbar=False,
                ax=ax
            )

            ax.set_title(
                selected_model.replace("_", " ").title(),
                fontsize=14,
                pad=15
            )
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        else:
            st.warning("Confusion matrix not found.")

        st.divider()

        # Classification report
        st.markdown("### Detailed Classification Report")

        report_path = results_path / f"{selected_model}_report.txt"

        if report_path.exists():

            report = report_path.read_text(encoding="utf-8")

            st.code(report, language="text")

        else:
            st.warning("Classification report not found.")

        st.caption(
            "Evaluation performed on the same held-out test set "
            "(546 samples, 20% of the dataset)."
        )

    else:
        st.error("Model comparison results not found.")

# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "All metrics are expressed as percentages. "
    "Higher values indicate better performance."
)

