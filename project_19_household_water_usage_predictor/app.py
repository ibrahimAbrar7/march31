"""Estimate household water use for an educational demonstration."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "water_usage_training_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "household_members",
    "showers_per_person_per_day",
    "average_shower_minutes",
    "shower_flow_liters_per_minute",
    "laundry_loads_per_week",
    "garden_watering_minutes_per_day",
    "garden_flow_liters_per_minute",
    "other_use_liters_per_person_per_day",
]

st.set_page_config(
    page_title="Household Water Usage Predictor",
    page_icon="💧",
    layout="centered",
)

st.title("Household Water Usage Predictor")
st.write(
    "Enter household and daily activity details to estimate water use in "
    "litres per day."
)
st.info(
    "This classroom estimate uses your entered shower, laundry, garden, and "
    "other-use assumptions. It is not a meter reading or a complete measure "
    "of household consumption."
)
st.caption(
    "SDG 6: Clean Water and Sanitation — an educational connection to water "
    "use. This app does not measure SDG progress."
)

if not MODEL_PATH.is_file():
    st.error(
        "The trained model is missing. Run `python generate_data.py` and "
        "then `python train_model.py` in this project folder."
    )
    st.stop()

try:
    with MODEL_PATH.open("rb") as model_file:
        model_bundle = pickle.load(model_file)
except (EOFError, ImportError, TypeError, ValueError, pickle.UnpicklingError) as error:
    st.error(
        "The model could not be loaded. Run `python train_model.py` again. "
        f"Details: {error}"
    )
    st.stop()

if model_bundle.get("sklearn_version") != sklearn.__version__:
    st.error(
        "The model was trained with a different scikit-learn version. "
        "Run `python train_model.py` again in this environment."
    )
    st.stop()

st.subheader("Enter household details")
with st.form("water_usage_inputs"):
    household_members = st.number_input(
        "Household members",
        min_value=1,
        max_value=10,
        value=4,
        step=1,
    )
    showers_per_person_per_day = st.number_input(
        "Showers per person per day",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.1,
    )
    average_shower_minutes = st.number_input(
        "Average shower duration (minutes)",
        min_value=3.0,
        max_value=20.0,
        value=8.0,
        step=0.5,
    )
    shower_flow_liters_per_minute = st.number_input(
        "Shower flow rate (litres per minute)",
        min_value=5.0,
        max_value=15.0,
        value=9.0,
        step=0.5,
        help="Use a measured flow rate or manufacturer information if available.",
    )
    laundry_loads_per_week = st.number_input(
        "Laundry loads per week",
        min_value=0,
        max_value=14,
        value=4,
        step=1,
    )
    garden_watering_minutes_per_day = st.number_input(
        "Garden watering time per day (minutes)",
        min_value=0.0,
        max_value=120.0,
        value=10.0,
        step=1.0,
    )
    garden_flow_liters_per_minute = st.number_input(
        "Garden hose flow rate (litres per minute)",
        min_value=3.0,
        max_value=12.0,
        value=6.0,
        step=0.5,
    )
    other_use_liters_per_person_per_day = st.number_input(
        "Other water use per person per day (litres)",
        min_value=15.0,
        max_value=100.0,
        value=45.0,
        step=5.0,
        help=(
            "An illustrative allowance for activities not entered separately, "
            "such as cooking, cleaning, and toilet use."
        ),
    )
    submitted = st.form_submit_button("Estimate daily water use", type="primary")

if submitted:
    values = {
        "household_members": household_members,
        "showers_per_person_per_day": showers_per_person_per_day,
        "average_shower_minutes": average_shower_minutes,
        "shower_flow_liters_per_minute": shower_flow_liters_per_minute,
        "laundry_loads_per_week": laundry_loads_per_week,
        "garden_watering_minutes_per_day": garden_watering_minutes_per_day,
        "garden_flow_liters_per_minute": garden_flow_liters_per_minute,
        "other_use_liters_per_person_per_day": (
            other_use_liters_per_person_per_day
        ),
    }
    inputs = pd.DataFrame([values], columns=FEATURES)
    model_estimate = max(
        0.0,
        float(model_bundle["model"].predict(inputs)[0]),
    )

    shower_liters = (
        household_members
        * showers_per_person_per_day
        * average_shower_minutes
        * shower_flow_liters_per_minute
    )
    laundry_liters = laundry_loads_per_week * 65 / 7
    garden_liters = (
        garden_watering_minutes_per_day * garden_flow_liters_per_minute
    )
    other_liters = (
        household_members * other_use_liters_per_person_per_day
    )
    formula_estimate = (
        shower_liters + laundry_liters + garden_liters + other_liters
    )

    formula_column, model_column = st.columns(2)
    formula_column.metric("Activity estimate", f"{formula_estimate:,.0f} L/day")
    model_column.metric("Regression estimate", f"{model_estimate:,.0f} L/day")
    st.caption(
        "The activity estimate uses a transparent formula: shower use + "
        "laundry use (illustrative 65 L per load) + garden use + the entered "
        "other-use allowance. The model was trained on synthetic examples "
        "based on similar assumptions."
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
    metric_one.metric("Test MAE", f"{metrics['mae']:,.1f} L/day")
    metric_two.metric("Test RMSE", f"{metrics['rmse']:,.1f} L/day")
    metric_three.metric("Test R²", f"{metrics['r_squared']:.3f}")
    st.dataframe(training_data.head(10), hide_index=True, width="stretch")
    st.download_button(
        "Download training data",
        data=training_data.to_csv(index=False),
        file_name="water_usage_training_data.csv",
        mime="text/csv",
    )
    st.caption(
        "Metrics describe fit to generated examples only; they do not show "
        "accuracy on measured household water use."
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")

st.caption(
    "For an informative estimate, use locally measured flow rates and "
    "household information. Actual use varies with appliances, habits, leaks, "
    "and water pressure."
)
