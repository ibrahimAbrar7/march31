"""Estimate potential rainwater collection for a classroom demonstration."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "rainwater_training_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "roof_area_m2",
    "rainfall_mm",
    "effective_collection_factor",
]

st.set_page_config(
    page_title="Rainwater Harvesting Potential Estimator",
    page_icon="🌧️",
    layout="centered",
)

st.title("Rainwater Harvesting Potential Estimator")
st.write(
    "Explore how roof catchment area, rainfall, and collection losses affect "
    "a simplified estimate of potential rainwater."
)
st.info(
    "Educational estimate only. Actual collection depends on roof material, "
    "system design, rainfall measurement, first-flush diversion, leaks, and "
    "storage. Do not use this app as an engineering design."
)
st.caption(
    "SDG 6: Clean Water and Sanitation — an educational connection to water "
    "conservation. This app does not measure SDG progress."
)

if not MODEL_PATH.is_file():
    st.error(
        "The trained model is missing. Run `python generate_data.py` and "
        "then `python train_model.py` in this project folder."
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

st.subheader("Estimate for a chosen rainfall period")
period_name = st.text_input("Period name", value="Example month")
with st.form("rainwater_inputs"):
    roof_area_m2 = st.number_input(
        "Effective roof catchment area (m²)",
        min_value=25.0,
        max_value=500.0,
        value=100.0,
        step=5.0,
        help="Use the roof area that can actually drain into the system.",
    )
    rainfall_mm = st.number_input(
        "Rainfall during this period (mm)",
        min_value=0.0,
        max_value=500.0,
        value=100.0,
        step=5.0,
        help="Use a local rain-gauge or trusted local rainfall record.",
    )
    effective_factor = st.number_input(
        "Effective collection factor (0.55–0.95)",
        min_value=0.55,
        max_value=0.95,
        value=0.80,
        step=0.01,
        help=(
            "This illustrative factor represents runoff and collection losses. "
            "The default is not a universal value; use a locally justified "
            "factor for any real assessment."
        ),
    )
    estimate = st.form_submit_button("Estimate potential collection", type="primary")

if estimate:
    features = pd.DataFrame(
        [
            {
                "roof_area_m2": roof_area_m2,
                "rainfall_mm": rainfall_mm,
                "effective_collection_factor": effective_factor,
            }
        ],
        columns=FEATURES,
    )
    model_estimate = max(
        0.0,
        float(model_bundle["model"].predict(features)[0]),
    )
    formula_estimate = roof_area_m2 * rainfall_mm * effective_factor

    st.markdown(f"**Period:** {period_name.strip() or 'Unspecified period'}")
    formula_column, model_column = st.columns(2)
    formula_column.metric(
        "Formula estimate",
        f"{formula_estimate:,.0f} L",
    )
    model_column.metric(
        "Model demonstration",
        f"{model_estimate:,.0f} L",
    )
    st.caption(
        "Formula: rainfall (mm) × roof area (m²) × effective collection "
        "factor. The model is trained on synthetic examples made from this "
        "simplified formula; its estimate is not independently validated."
    )

st.subheader("Training data and model evaluation")
if DATA_PATH.is_file():
    training_data = pd.read_csv(DATA_PATH)
    metrics = model_bundle["metrics"]
    st.write(
        f"Generated examples: {model_bundle['sample_count']} | "
        f"Training examples: {model_bundle['training_count']} | "
        f"Held-out test examples: {model_bundle['test_count']}"
    )
    metric_one, metric_two, metric_three = st.columns(3)
    metric_one.metric("Test MAE", f"{metrics['mae']:,.1f} L")
    metric_two.metric("Test RMSE", f"{metrics['rmse']:,.1f} L")
    metric_three.metric("Test R²", f"{metrics['r_squared']:.3f}")
    st.scatter_chart(
        training_data,
        x="rainfall_mm",
        y="harvestable_liters",
    )
    st.dataframe(training_data.head(10), hide_index=True, width="stretch")
    st.caption(
        "These metrics show how closely the model reproduces synthetic "
        "formula-generated examples. They do not measure performance on real "
        "roofs or rainfall systems."
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")

st.caption(
    "For real planning, verify rainfall, roof area, collection losses, "
    "storage, local requirements, and system design with appropriate local "
    "sources or qualified professionals."
)
