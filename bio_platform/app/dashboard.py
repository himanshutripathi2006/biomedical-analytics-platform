import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import pandas as pd
import plotly.express as px
import streamlit as st
from bio_platform.models.predict import predict_df
from bio_platform.models.train import METRICS_PATH, MODEL_PATH, train
from bio_platform.pipelines.ingest import load_datasets
from bio_platform.pipelines.preprocess import clean_biomedical_df

st.set_page_config(page_title="Autonomous Biomedical Analytics", layout="wide")
st.title("Autonomous Biomedical Data Analytics Platform")
st.caption("Demo note: Synthetic/derived labels are used for pipeline verification; replace target columns for clinical claims.")

col_btn, col_dl = st.columns([1, 2])
with col_btn:
    if st.button("Train / Retrain Model"):
        train()
        st.success("Model and metrics updated.")

if not MODEL_PATH.exists():
    train()

bundle_feats = []
try:
    import joblib
    bundle_feats = joblib.load(MODEL_PATH).get("features", [])
except Exception:
    pass

uploaded = st.file_uploader("Upload biomedical CSV (optional)", type="csv")
raw_df = pd.read_csv(uploaded) if uploaded else load_datasets()
X, y, meta = clean_biomedical_df(raw_df)

if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())
    m1, m2, m3 = st.columns(3)
    m1.metric("Holdout ROC-AUC", f"{metrics.get('roc_auc_holdout', 0):.3f}")
    m2.metric("5-Fold CV ROC-AUC", f"{metrics.get('roc_auc_cv_mean', 0):.3f}")
    m3.metric("F1 Score", f"{metrics.get('f1', 0):.3f}")

with col_dl:
    if bundle_feats:
        sample = pd.DataFrame({
            "sample_id": ["DEMO_1", "DEMO_2"],
            "source": ["Teacher_Test", "Teacher_Test"],
            **{f: [10.5, 8.2] for f in bundle_feats},
        })
        st.download_button(
            "Download matching sample CSV",
            sample.to_csv(index=False).encode("utf-8"),
            file_name="sample_batch.csv",
            mime="text/csv",
        )

st.subheader("Integrated Dataset Preview")
st.dataframe(pd.concat([meta, X], axis=1).head(20), use_container_width=True)

try:
    preds = predict_df(raw_df)
    st.subheader("Predictions & Visualization")
    fig = px.histogram(
        preds,
        x="pred_prob",
        color="source" if "source" in preds else None,
        nbins=25,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(preds.head(25), use_container_width=True)
except ValueError as err:
    st.warning(str(err))
