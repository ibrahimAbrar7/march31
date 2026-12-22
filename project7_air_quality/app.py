"""Simple Streamlit demo for the Smart Air Quality Prediction System."""

import math
import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "air_quality_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = ["pm25", "pm10", "no2", "so2", "co", "o3"]
INPUT_RANGES = {
    "pm25": (0.0, 250.0),
    "pm10": (0.0, 350.0),
    "no2": (0.0, 120.0),
    "so2": (0.0, 80.0),
    "co": (0.0, 10.0),
    "o3": (0.0, 180.0),
}
DISPLAY_NAMES = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "Nitrogen dioxide (NO₂)",
    "so2": "Sulfur dioxide (SO₂)",
    "co": "Carbon monoxide (CO)",
    "o3": "Ozone (O₃)",
}

st.set_page_config(
    page_title="Smart Air Quality Prediction",
    page_icon="🌫️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #eef7fb 0%, #ffffff 48%); }
    .hero {
        padding: 1.8rem 2rem;
        margin: 0.4rem 0 1.3rem 0;
        border-radius: 20px;
        color: #ffffff;
        background: linear-gradient(120deg, #164e63, #0e7490);
    }
    .hero h1 { color: #ffffff; margin: 0.25rem 0 0.4rem; }
    .hero p { color: #e4f7fc; margin: 0; font-size: 1.05rem; }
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
      <div><strong>CBSE Class XII Artificial Intelligence · SDG 3</strong></div>
      <h1>Smart Air Quality Prediction System</h1>
      <p>Explore a machine-learning classification example using common air
      pollutant measurements.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational demonstration only. The included data and category labels "
    "are synthetic. This is not an official Air Quality Index (AQI), air-quality "
    "monitor, or health assessment."
)

if not DATA_PATH.is_file():
    st.error("Dataset not found. Run `python generate_data.py` in this folder first.")
    st.stop()
if not MODEL_PATH.is_file():
    st.error("Trained model not found. Run `python train_model.py` in this folder first.")
    st.stop()

try:
    with MODEL_PATH.open("rb") as model_file:
        model_bundle = pickle.load(model_file)
except (EOFError, ImportError, TypeError, ValueError) as error:
    st.error(
        "The saved model could not be loaded. Activate the same Python "
        "environment used to run this app, then run `python train_model.py` "
        f"again. Details: {error}"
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

st.subheader("Enter pollutant measurements")
st.caption(
    "The input ranges are for this synthetic dataset only. Values are not "
    "official reporting limits or health guidelines."
)

with st.form("air_quality_measurements"):
    first_column, second_column, third_column = st.columns(3)

    with first_column:
        pm25 = st.number_input("PM2.5 (µg/m³)", 0.0, 250.0, 35.0, 1.0)
        pm10 = st.number_input("PM10 (µg/m³)", 0.0, 350.0, 80.0, 1.0)
    with second_column:
        no2 = st.number_input("Nitrogen dioxide (ppb)", 0.0, 120.0, 30.0, 1.0)
        so2 = st.number_input("Sulfur dioxide (ppb)", 0.0, 80.0, 15.0, 1.0)
    with third_column:
        co = st.number_input("Carbon monoxide (ppm)", 0.0, 10.0, 1.5, 0.1)
        o3 = st.number_input("Ozone (ppb)", 0.0, 180.0, 50.0, 1.0)

    submitted = st.form_submit_button(
        "Predict synthetic category", type="primary", width="stretch"
    )

if submitted:
    measurement_values = {
        "pm25": float(pm25),
        "pm10": float(pm10),
        "no2": float(no2),
        "so2": float(so2),
        "co": float(co),
        "o3": float(o3),
    }

    invalid_measurements = []
    for feature, value in measurement_values.items():
        minimum, maximum = INPUT_RANGES[feature]
        if not math.isfinite(value) or not minimum <= value <= maximum:
            invalid_measurements.append(DISPLAY_NAMES[feature])

    if invalid_measurements:
        st.error(
            "Check the entered values. These measurements are outside the "
            "ranges used by the synthetic dataset: "
            + ", ".join(invalid_measurements)
        )
    else:
        input_frame = pd.DataFrame([measurement_values], columns=FEATURES)
        prediction = model_bundle["model"].predict(input_frame)[0]
        st.success(f"### Predicted category: {prediction}")
        st.caption(
            "This is a category learned from synthetic examples. It does not "
            "indicate whether air is safe or harmful."
        )

st.divider()
left_column, right_column = st.columns([1.2, 1])
with left_column:
    st.subheader("About SDG 3")
    st.write(
        "**Sustainable Development Goal 3 — Good Health and Well-Being** "
        "aims to ensure healthy lives and promote well-being for all. Air "
        "quality is relevant to health, and this classroom project demonstrates "
        "how pollutant data can be used in a basic AI classification workflow."
    )
with right_column:
    st.subheader("About the teaching data")
    st.write(
        "The CSV is generated locally by `generate_data.py` using random "
        "measurements and a made-up scoring rule. It contains no real air samples "
        "and does not use official AQI thresholds."
    )

dataset = pd.read_csv(DATA_PATH)
with st.expander("Explore the synthetic dataset"):
    st.write(f"Dataset size: {len(dataset)} examples")
    st.bar_chart(dataset["category"].value_counts())
    st.dataframe(dataset.head(10), hide_index=True, width="stretch")
