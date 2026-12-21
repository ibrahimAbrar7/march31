"""Streamlit dashboard for the SDG 7 household energy-use project."""

import math
import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "household_members",
    "outdoor_temperature_c",
    "air_conditioner_hours",
    "heating_hours",
    "fan_hours",
    "lighting_hours",
    "other_appliance_hours",
    "weekend",
]
INPUT_RANGES = {
    "household_members": (1.0, 7.0),
    "outdoor_temperature_c": (0.0, 45.0),
    "air_conditioner_hours": (0.0, 12.0),
    "heating_hours": (0.0, 10.0),
    "fan_hours": (0.0, 16.0),
    "lighting_hours": (3.0, 12.0),
    "other_appliance_hours": (1.0, 14.0),
    "weekend": (0.0, 1.0),
}
DISPLAY_NAMES = {
    "household_members": "Household members",
    "outdoor_temperature_c": "Outdoor temperature",
    "air_conditioner_hours": "Air-conditioner hours",
    "heating_hours": "Heating hours",
    "fan_hours": "Fan hours",
    "lighting_hours": "Lighting hours",
    "other_appliance_hours": "Other appliance hours",
    "weekend": "Weekend",
}


def validate_inputs(values):
    """Check that every submitted value is finite and within demo ranges."""
    for feature, value in values.items():
        minimum, maximum = INPUT_RANGES[feature]
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(
                f"{DISPLAY_NAMES[feature]} must be between {minimum:g} and {maximum:g}."
            )


st.set_page_config(
    page_title="Smart Energy Use Predictor | SDG 7",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f1f8f3 0%, #ffffff 45%);
        color: #1f2937;
    }
    .stApp p, .stApp h2, .stApp h3,
    .stApp [data-testid="stMarkdownContainer"] {
        color: #1f2937;
    }
    .stApp [data-testid="stWidgetLabel"] p {
        color: #1f2937 !important;
    }
    .energy-result {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border-left: 5px solid #15803d;
        background: #e8f5e9;
        color: #14532d !important;
        font-size: 1.25rem;
        font-weight: 700;
    }
    .hero {
        padding: 1.8rem 2rem;
        margin: 0.4rem 0 1.4rem 0;
        border-radius: 20px;
        color: #ffffff;
        background: linear-gradient(120deg, #14532d, #15803d 65%, #65a30d);
    }
    .hero h1 { color: #ffffff; margin: 0.3rem 0 0.5rem; }
    .hero p { color: #ecfdf5; margin: 0; font-size: 1.05rem; }
    @media (max-width: 700px) {
        .hero { padding: 1.3rem; border-radius: 14px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <strong>CBSE Class XII Artificial Intelligence · SDG 7</strong>
      <h1>Smart Household Energy Use Predictor</h1>
      <p>Explore how household and weather inputs can be used to estimate
      daily electricity consumption.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "This capstone uses synthetic teaching data. Its estimate is not a utility "
    "bill prediction, energy audit, or scientifically validated measurement."
)

if not MODEL_PATH.is_file():
    st.error("Model not found. Run `python train_model.py` in this folder first.")
    st.stop()

try:
    with MODEL_PATH.open("rb") as model_file:
        model_bundle = pickle.load(model_file)
except (EOFError, ImportError, TypeError, ValueError) as error:
    st.error(
        "The saved model could not be loaded. This can happen when it was "
        "trained with a different scikit-learn version. Activate the same "
        "Python environment used to run this app, then run `python "
        "train_model.py` again. Details: " + str(error)
    )
    st.stop()

model_version = model_bundle.get("sklearn_version")
if model_version and model_version != sklearn.__version__:
    st.error(
        f"Model version mismatch: it was trained with scikit-learn "
        f"{model_version}, but this app uses {sklearn.__version__}. "
        "Run `python train_model.py` in this environment to retrain the model."
    )
    st.stop()

st.write(
    "Enter approximate household details and appliance-use hours to see the "
    "model's estimated daily consumption."
)

with st.form("energy_inputs"):
    st.subheader("Household and usage details")
    first_column, second_column, third_column = st.columns(3)

    with first_column:
        household_members = st.number_input(
            "Household members", 1, 7, 3, 1
        )
        outdoor_temperature = st.number_input(
            "Outdoor temperature (°C)", 0.0, 45.0, 25.0, 0.5
        )
        weekend = st.selectbox("Day type", ["Weekday", "Weekend"])
    with second_column:
        air_conditioner_hours = st.number_input(
            "Air-conditioner use (hours/day)", 0.0, 12.0, 2.0, 0.5
        )
        heating_hours = st.number_input(
            "Heating use (hours/day)", 0.0, 10.0, 0.0, 0.5
        )
        fan_hours = st.number_input(
            "Fan use (hours/day)", 0.0, 16.0, 6.0, 0.5
        )
    with third_column:
        lighting_hours = st.number_input(
            "Lighting use (hours/day)", 3.0, 12.0, 6.0, 0.5
        )
        other_appliance_hours = st.number_input(
            "Other appliances (hours/day)", 1.0, 14.0, 5.0, 0.5
        )

    submitted = st.form_submit_button(
        "Estimate daily energy use", type="primary", width="stretch"
    )

if submitted:
    input_values = {
        "household_members": float(household_members),
        "outdoor_temperature_c": float(outdoor_temperature),
        "air_conditioner_hours": float(air_conditioner_hours),
        "heating_hours": float(heating_hours),
        "fan_hours": float(fan_hours),
        "lighting_hours": float(lighting_hours),
        "other_appliance_hours": float(other_appliance_hours),
        "weekend": float(weekend == "Weekend"),
    }

    try:
        validate_inputs(input_values)
    except ValueError as error:
        st.error(str(error))
    else:
        input_frame = pd.DataFrame([input_values], columns=FEATURES)
        estimate = float(model_bundle["model"].predict(input_frame)[0])

        st.markdown(
            f'<div class="energy-result">Estimated daily use: '
            f'{estimate:.1f} kWh</div>',
            unsafe_allow_html=True,
        )
        st.metric(
            "Generated-data reference average",
            f"{model_bundle['metrics']['mean_daily_energy_kwh']:.1f} kWh/day",
        )
        st.caption(
            "This estimate demonstrates regression on generated examples. "
            "Actual household use depends on appliance efficiency, weather, "
            "building conditions, and measurement data."
        )

st.divider()
sdg_column, model_column = st.columns([1.2, 1])
with sdg_column:
    st.subheader("SDG 7 — Affordable and Clean Energy")
    st.write(
        "SDG 7 aims to ensure access to affordable, reliable, sustainable, and "
        "modern energy for all. Understanding energy-use patterns can support "
        "awareness and efficiency, while this classroom model only illustrates "
        "how AI regression works."
    )
with model_column:
    st.subheader("Model overview")
    st.write(
        f"Algorithm: Random Forest Regression  \n"
        f"Training examples: {model_bundle['metrics']['sample_count']:,} synthetic rows"
    )
    st.write(
        f"Test MAE: {model_bundle['metrics']['mae']:.2f} kWh/day  \n"
        f"Test R-squared: {model_bundle['metrics']['r_squared']:.3f}"
    )
    st.caption(
        "Evaluation uses a held-out split from the same synthetic data and does "
        "not indicate real-world accuracy."
    )

st.caption(
    "Synthetic examples are generated inside train_model.py and are not "
    "measurements from real households."
)
