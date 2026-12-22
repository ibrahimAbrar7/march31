"""Estimate weekly beach litter with a classroom regression model."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "beach_litter_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = ["daily_visitors", "public_bins", "cleanup_days_per_week"]

st.set_page_config(
    page_title="Beach Litter Estimator",
    page_icon="🌊",
    layout="centered",
)

st.title("Beach Litter Estimator")
st.write(
    "Explore how beach visitors, public bins, and cleanup frequency relate "
    "to an illustrative estimate of litter items collected each week."
)
st.info(
    "This classroom demonstration uses synthetic data. It does not measure "
    "real litter or predict actual beach conditions."
)

if not MODEL_PATH.is_file():
    st.error(
        "Model not found. Run `python generate_data.py` and then "
        "`python train_model.py` in this folder."
    )
    st.stop()

with MODEL_PATH.open("rb") as model_file:
    model_bundle = pickle.load(model_file)

if model_bundle.get("sklearn_version") != sklearn.__version__:
    st.error(
        "The model was trained with a different scikit-learn version. "
        "Run `python train_model.py` again in this environment."
    )
    st.stop()

with st.form("beach_inputs"):
    daily_visitors = st.slider("Average visitors per day", 100, 3000, 1000, 50)
    public_bins = st.slider("Public bins", 0, 25, 10)
    cleanup_days = st.slider("Cleanup days per week", 0, 7, 3)
    submitted = st.form_submit_button("Estimate weekly litter", type="primary")

if submitted:
    activities = pd.DataFrame(
        [
            {
                "daily_visitors": daily_visitors,
                "public_bins": public_bins,
                "cleanup_days_per_week": cleanup_days,
            }
        ],
        columns=FEATURES,
    )
    litter_items = max(
        0.0,
        float(model_bundle["model"].predict(activities)[0]),
    )
    st.metric("Estimated litter items per week", f"{litter_items:,.0f}")
    st.caption(
        "This estimate demonstrates a model workflow; it should not be used "
        "to plan real cleanup or waste services."
    )

st.divider()
st.subheader("Training data")

if DATA_PATH.is_file():
    data = pd.read_csv(DATA_PATH)
    st.write(f"Synthetic examples used for training: {model_bundle['sample_count']}")
    st.dataframe(data.head(10), use_container_width=True)
    st.scatter_chart(data, x="daily_visitors", y="estimated_litter_items_per_week")
    st.caption(
        f"Held-out test MAE: {model_bundle['mean_absolute_error']:.1f} items/week. "
        "Evaluation metrics describe synthetic examples only."
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")

st.caption("SDG 14: Life Below Water")
