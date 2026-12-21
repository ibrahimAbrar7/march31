"""A simple school-garden seedling estimator for SDG 2: Zero Hunger."""

import pickle
from pathlib import Path

import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"

st.set_page_config(
    page_title="School Garden Growth Log | SDG 2",
    page_icon="🌱",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp { background: #eeedff; color: #28234a; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 760px; padding-top: 2rem; }
    h1, h2, h3 { color: #28234a !important; }
    .stamp {
        display: inline-block; padding: .35rem .65rem;
        background: #d7ed69; color: #28234a;
        font: 800 .72rem monospace; letter-spacing: .12em;
    }
    .specimen {
        padding: 1.4rem; border: 2px solid #5546a5;
        border-radius: 4px 24px 4px 24px; background: #fffefa;
        box-shadow: 7px 7px 0 #c9c4ee;
    }
    div[data-testid="stMetricValue"] { color: #5546a5; }
    .stButton > button {
        min-height: 3rem; border: 0; border-radius: 4px 16px;
        background: #5546a5; color: white; font-weight: 800;
    }
    .stButton > button:hover { background: #40347f; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error(
        "Model not found. Run `python generate_data.py` and then "
        "`python trainingdata.py` in this folder."
    )
    st.stop()

try:
    with MODEL_PATH.open("rb") as model_file:
        model_bundle = pickle.load(model_file)
except (EOFError, ImportError, TypeError, ValueError, pickle.UnpicklingError) as error:
    st.error(
        "The model could not be loaded. Run `python trainingdata.py` again "
        f"in this environment. Details: {error}"
    )
    st.stop()

if model_bundle.get("sklearn_version") != sklearn.__version__:
    st.error(
        "The model was trained with a different scikit-learn version. "
        "Run `python trainingdata.py` in this environment, then restart the app."
    )
    st.stop()

st.markdown('<div class="stamp">SCHOOL GARDEN FIELD LOG · SDG 2</div>', unsafe_allow_html=True)
st.title("How tall might this seedling be?")
st.write(
    "Record a few growing conditions to get an illustrative height estimate "
    "for a classroom garden activity."
)
st.info(
    "SDG 2: Zero Hunger. This learning demo uses synthetic data; plant growth "
    "depends on species, soil, climate, and many other conditions."
)

with st.form("growth_log"):
    age_days = st.slider("Days since sprouting", 1, 30, 12)
    sunlight_hours = st.slider("Average sunlight per day", 0.0, 12.0, 6.0, 0.5)
    watering_days = st.slider("Days watered this week", 1, 7, 5)
    submitted = st.form_submit_button("Add to field log")

if submitted:
    growth_index = (
        age_days
        * (0.7 + sunlight_hours / 20)
        * (0.75 + watering_days / 20)
    )
    estimated_height = max(
        0.0,
        float(model_bundle["model"].predict([[growth_index]])[0]),
    )

    st.markdown('<div class="specimen">', unsafe_allow_html=True)
    st.caption("FIELD NOTE · ESTIMATED HEIGHT")
    st.metric("Seedling growth", f"{estimated_height:.1f} cm")
    st.write("Use this as a prompt to observe and record the real plant over time.")
    st.markdown("</div>", unsafe_allow_html=True)

with st.expander("About the model"):
    st.write(
        f"Linear regression trained on {model_bundle['sample_count']} generated "
        "examples using `generate_data.py`."
    )
    st.caption(
        f"Test-set MAE: {model_bundle['mean_absolute_error']:.2f} cm. "
        "This score reflects synthetic data, not real plants."
    )
