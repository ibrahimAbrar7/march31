"""Streamlit demo for estimating public transport service gaps."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "transport_gap_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "population_density",
    "stops_per_km2",
    "services_per_hour",
    "walk_minutes",
    "accessibility_score",
]

st.set_page_config(
    page_title="Public Transport Gap Planner",
    page_icon="🚌",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero {
        padding: 1.5rem 2rem;
        margin-bottom: 1.2rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(120deg, #155e75, #0d9488);
    }
    .hero h1 { color: white; margin-bottom: 0.35rem; }
    .hero p { color: #ccfbf1; margin-bottom: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <strong>CBSE Class XII Artificial Intelligence · SDG 11</strong>
      <h1>Public Transport Service-Gap Planner</h1>
      <p>Compare neighborhood access needs and available public transport in a
      synthetic planning exercise.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.info(
    "This is an educational priority-ranking tool using generated data. "
    "It must not replace surveys, accessibility audits, traffic studies, or "
    "public consultation."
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

left, right = st.columns([1.25, 1])

with left:
    st.subheader("Describe a neighborhood")
    population_density = st.slider(
        "Population density (people per km²)",
        800,
        18000,
        6000,
        100,
    )
    stops_per_km2 = st.slider("Public transport stops per km²", 1, 24, 8)
    services_per_hour = st.slider("Services per hour at the nearest stop", 2, 20, 8)
    walk_minutes = st.slider("Average walking time to the nearest stop", 3, 30, 12)
    accessibility_score = st.select_slider(
        "Area access and route accessibility",
        options=[1, 2, 3, 4, 5],
        value=3,
        help="1 = major barriers; 5 = well-connected and accessible.",
    )

    analyze = st.button("Estimate service gap", type="primary")

with right:
    st.subheader("Why these factors matter")
    st.write(
        "Dense neighborhoods may need more frequent and accessible service. "
        "Good stop coverage, frequent vehicles, short walking distances, and "
        "accessible routes can reduce transport exclusion."
    )
    st.caption(
        "Population density and mobility needs should be studied together; "
        "density alone does not determine transport quality."
    )

if analyze:
    neighborhood = pd.DataFrame([{
        "population_density": population_density,
        "stops_per_km2": stops_per_km2,
        "services_per_hour": services_per_hour,
        "walk_minutes": walk_minutes,
        "accessibility_score": accessibility_score,
    }], columns=FEATURES)

    prediction = model_bundle["model"].predict(neighborhood)[0]
    probabilities = model_bundle["model"].predict_proba(neighborhood)[0]
    classes = model_bundle["model"].classes_
    confidence = max(probabilities)

    if prediction == "High":
        st.error(f"Model priority: **High service gap**")
    elif prediction == "Moderate":
        st.warning(f"Model priority: **Moderate service gap**")
    else:
        st.success(f"Model priority: **Low service gap**")

    st.metric("Model vote share", f"{confidence:.1%}")
    st.caption(
        "The result is a classroom classification based on generated patterns, "
        "not an official service assessment."
    )

    probability_frame = pd.DataFrame({
        "Service gap": classes,
        "Model vote share": probabilities,
    }).set_index("Service gap")
    st.bar_chart(probability_frame)

st.divider()
st.subheader("Training data")

if DATA_PATH.is_file():
    data = pd.read_csv(DATA_PATH)
    st.write(f"Synthetic examples used for training: {model_bundle['sample_count']}")
    st.dataframe(data.head(10), hide_index=True, width="stretch")
    st.bar_chart(data["service_gap"].value_counts())
    st.caption(
        f"Held-out test accuracy on synthetic examples: "
        f"{model_bundle['accuracy']:.1%}"
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")

st.caption(
    "SDG 11: Sustainable Cities and Communities — inclusive, safe, resilient "
    "and sustainable transport."
)
