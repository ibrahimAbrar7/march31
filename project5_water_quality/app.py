"""Simple Streamlit demo for the Smart Water Quality Prediction System."""

import math
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "water_quality_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "ph",
    "hardness",
    "solids",
    "chloramines",
    "sulfate",
    "conductivity",
    "organic_carbon",
    "trihalomethanes",
    "turbidity",
]
INPUT_RANGES = {
    "ph": (4.5, 9.5),
    "hardness": (50.0, 300.0),
    "solids": (500.0, 30000.0),
    "chloramines": (0.1, 10.0),
    "sulfate": (100.0, 500.0),
    "conductivity": (100.0, 2000.0),
    "organic_carbon": (1.0, 30.0),
    "trihalomethanes": (0.0, 150.0),
    "turbidity": (0.0, 10.0),
}

st.set_page_config(
    page_title="Smart Water Quality Prediction",
    page_icon="💧",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #eef8fc 0%, #ffffff 48%); }
    .hero {
        padding: 1.8rem 2rem;
        margin: 0.4rem 0 1.3rem 0;
        border-radius: 20px;
        color: white;
        background: linear-gradient(120deg, #075985, #0891b2);
    }
    .hero h1 { color: white; margin: 0.25rem 0 0.4rem; }
    .hero p { color: #e4f7fc; margin: 0; font-size: 1.05rem; }
    .notice {
        border-left: 5px solid #e4a11b;
        background: #fff8e8;
        padding: 1rem 1.2rem;
        border-radius: 8px;
    }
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
      <div><strong>CBSE Class XII Artificial Intelligence · SDG 6</strong></div>
      <h1>Smart Water Quality Prediction System</h1>
      <p>Explore a simple machine-learning classification example using
      water-quality measurements.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational demonstration only. The generated dataset and its labels are "
    "synthetic. This prediction is not a scientifically validated drinking-water "
    "safety assessment; do not use it to decide whether water is safe to drink."
)

if not DATA_PATH.is_file():
    st.error("Dataset not found. Run `python generate_data.py` in this folder first.")
    st.stop()
if not MODEL_PATH.is_file():
    st.error(
        "Trained model not found. Run `python train_model.py` in this folder first."
    )
    st.stop()

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

st.subheader("Enter water measurements")
st.caption(
    "Values are limited to the ranges used by this synthetic teaching dataset. "
    "The units are illustrative and are not laboratory guidance."
)

with st.form("water_measurements"):
    first_column, second_column, third_column = st.columns(3)

    with first_column:
        ph = st.number_input("pH", 4.5, 9.5, 7.0, 0.1)
        hardness = st.number_input("Hardness", 50.0, 300.0, 150.0, 1.0)
        solids = st.number_input("Solids", 500.0, 30000.0, 15000.0, 100.0)
    with second_column:
        chloramines = st.number_input("Chloramines", 0.1, 10.0, 5.0, 0.1)
        sulfate = st.number_input("Sulfate", 100.0, 500.0, 300.0, 1.0)
        conductivity = st.number_input(
            "Conductivity", 100.0, 2000.0, 1000.0, 10.0
        )
    with third_column:
        organic_carbon = st.number_input(
            "Organic carbon", 1.0, 30.0, 15.0, 0.1
        )
        trihalomethanes = st.number_input(
            "Trihalomethanes", 0.0, 150.0, 75.0, 1.0
        )
        turbidity = st.number_input("Turbidity", 0.0, 10.0, 5.0, 0.1)

    submitted = st.form_submit_button(
        "Predict synthetic category", type="primary", width="stretch"
    )

if submitted:
    measurement_values = {
        "ph": float(ph),
        "hardness": float(hardness),
        "solids": float(solids),
        "chloramines": float(chloramines),
        "sulfate": float(sulfate),
        "conductivity": float(conductivity),
        "organic_carbon": float(organic_carbon),
        "trihalomethanes": float(trihalomethanes),
        "turbidity": float(turbidity),
    }

    invalid_measurements = []
    for feature, value in measurement_values.items():
        minimum, maximum = INPUT_RANGES[feature]
        if not math.isfinite(value) or not minimum <= value <= maximum:
            invalid_measurements.append(feature)

    if invalid_measurements:
        st.error(
            "Check the entered values. One or more measurements are outside "
            "the allowed input range."
        )
    else:
        input_frame = pd.DataFrame([measurement_values], columns=FEATURES)
        predicted_category = model.predict(input_frame)[0]
        category_score = model.predict_proba(input_frame)[0].max()
        st.success(f"### Predicted category: {predicted_category}")
        st.metric("Model vote share for this category", f"{category_score:.1%}")
        st.caption(
            "This score reflects the model's votes for a synthetic class. It is "
            "not a calibrated safety probability or a drinking-water assessment."
        )

st.divider()
sdg_left, sdg_right = st.columns([1.2, 1])
with sdg_left:
    st.subheader("About SDG 6")
    st.write(
        "**Sustainable Development Goal 6 — Clean Water and Sanitation** "
        "focuses on ensuring availability and sustainable management of water "
        "and sanitation for all. This classroom project introduces how data "
        "and AI might be explored in that context."
    )
with sdg_right:
    st.subheader("About the teaching data")
    st.write(
        "The CSV is generated locally by `generate_data.py` using random "
        "measurements and a made-up scoring rule. It contains no real water "
        "samples and does not use official safety limits."
    )

if DATA_PATH.is_file():
    dataset = pd.read_csv(DATA_PATH)
    with st.expander("Explore the synthetic dataset"):
        st.write(f"Dataset size: {len(dataset)} examples")
        st.bar_chart(dataset["category"].value_counts())
        st.dataframe(dataset.head(10), hide_index=True, width="stretch")
