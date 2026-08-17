"""Streamlit dashboard for Financial Fraud Detection."""
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
from src.config import MODEL_PATH, METADATA_PATH, DASHBOARD_DIR
from src.preprocessing import profile_dataset, detect_target
from src.utils import read_csv_safely, load_json
from src.model_training import train
from src.predict import FraudPredictor
from src.visualization import class_distribution, amount_distribution, risk_gauge

st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide")
st.markdown("""<style>.stApp{background:#0b1120;color:#e2e8f0}.hero{padding:2rem;border-radius:18px;background:linear-gradient(120deg,#1d4ed8,#7c3aed)}div[data-testid='stMetric']{background:#172033;padding:14px;border-radius:12px}</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data(file):
    return read_csv_safely(file)

def demo_data():
    return pd.DataFrame({"transaction_amount":[12,55,830,19,1200,74], "merchant_category":["grocery","fuel","electronics","grocery","travel","fuel"], "hour":[9,18,2,11,3,14], "is_fraud":[0,0,1,0,1,0]})

st.sidebar.title("🛡️ FraudShield AI")
page = st.sidebar.radio("Navigation", ["Home", "Problem Statement", "Dataset Overview", "EDA", "Model Training", "Model Performance", "Fraud Prediction", "Prediction History", "Download Prediction", "About"])
uploaded = st.sidebar.file_uploader("Upload transactions CSV", type="csv")
df = load_data(uploaded) if uploaded else demo_data()
target = detect_target(df)

if page == "Home":
    st.markdown("<div class='hero'><h1>Financial Fraud Detection</h1><p>Detect, explain and prioritize suspicious transactions.</p></div>", unsafe_allow_html=True)
    a,b,c = st.columns(3); a.metric("Transactions", f"{len(df):,}"); b.metric("Features", len(df.columns)); c.metric("Fraud rate", f"{df[target].mean()*100:.1f}%" if target and pd.api.types.is_numeric_dtype(df[target]) else "—")
    st.dataframe(df.head(), width="stretch")
elif page == "Problem Statement":
    st.title("Problem Statement"); st.write("Financial institutions need reliable, interpretable fraud signals to prioritize investigations while limiting false alerts.")
elif page == "Dataset Overview":
    st.title("Dataset Overview"); p = profile_dataset(df, target); st.json(p.__dict__); st.dataframe(df.describe(include="all").T, width="stretch")
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    if target: st.plotly_chart(class_distribution(df, target), width="stretch")
    numeric = df.select_dtypes("number").columns.tolist()
    if numeric: st.plotly_chart(amount_distribution(df, numeric[0]), width="stretch"); st.plotly_chart(px.imshow(df[numeric].corr(), text_auto=True, title="Correlation Heatmap"), width="stretch")
elif page == "Model Training":
    st.title("Model Training")
    st.info("Training compares available models. Optional XGBoost, LightGBM and CatBoost are used when installed.")
    if uploaded and st.button("Train and save best model", type="primary"):
        path = Path("dataset/dashboard_upload.csv"); df.to_csv(path, index=False)
        try:
            with st.spinner("Training candidate models..."): result = train(str(path), target)
            st.success(f"Saved {result['best_model']} to model/fraud_model.pkl")
            st.dataframe(pd.DataFrame(result["metrics"]).T)
        except Exception as exc: st.error(str(exc))
elif page == "Model Performance":
    st.title("Model Performance"); meta = load_json(METADATA_PATH)
    if meta: st.dataframe(pd.DataFrame(meta.get("metrics", {})).T, width="stretch")
    else: st.warning("Train a model from the Model Training page to see performance metrics.")
elif page == "Fraud Prediction":
    st.title("Fraud Prediction")
    if not MODEL_PATH.exists(): st.warning("No trained model yet. Upload a labelled dataset and train it first.")
    else:
        predictor = FraudPredictor(); features = load_json(METADATA_PATH).get("features", [])
        row = {col: st.text_input(col, "0") for col in features}
        if st.button("Assess risk", type="primary"):
            try:
                output = predictor.predict(pd.DataFrame([row])); probability = float(output["fraud_probability"].iloc[0]); st.plotly_chart(risk_gauge(probability), width="stretch"); st.success(f"Risk: {output['risk_level'].iloc[0]} ({probability:.2%})")
                DASHBOARD_DIR.mkdir(exist_ok=True); output.to_csv(DASHBOARD_DIR / "prediction_history.csv", mode="a", header=not (DASHBOARD_DIR / "prediction_history.csv").exists(), index=False)
            except Exception as exc: st.error(f"Prediction failed: {exc}")
    st.divider(); st.subheader("Batch CSV Prediction")
    batch = st.file_uploader("Upload unlabelled transactions for scoring", type="csv", key="batch_predict")
    if batch and MODEL_PATH.exists():
        try:
            result = FraudPredictor().predict(read_csv_safely(batch))
            st.dataframe(result.head(100), width="stretch")
            st.download_button("Download scored transactions", result.to_csv(index=False).encode("utf-8"), "fraud_predictions.csv", "text/csv")
        except Exception as exc: st.error(f"Batch prediction failed: {exc}")
elif page == "Prediction History":
    path = DASHBOARD_DIR / "prediction_history.csv"; st.title("Prediction History")
    st.dataframe(pd.read_csv(path) if path.exists() else pd.DataFrame({"message":["No predictions recorded."]}), width="stretch")
elif page == "Download Prediction":
    st.title("Download Results")
    path = DASHBOARD_DIR / "prediction_history.csv"
    if path.exists(): st.download_button("Download prediction history", path.read_bytes(), "fraud_predictions.csv", "text/csv")
    else: st.info("Make a prediction first.")
else:
    st.title("About"); st.write("An end-to-end, dataset-agnostic academic and portfolio project built with Python, scikit-learn, Plotly and Streamlit.")
