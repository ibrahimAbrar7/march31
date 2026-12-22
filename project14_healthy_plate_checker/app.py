"""An educational food-group variety demo using a classification model."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "plate_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "vegetables_percent",
    "fruit_percent",
    "whole_grains_percent",
    "protein_foods_percent",
    "other_foods_percent",
]

st.set_page_config(
    page_title="Healthy Plate Checker",
    page_icon="🥗",
    layout="centered",
)

st.title("Healthy Plate Checker")
st.write(
    "Explore how the proportions of different food groups can be used in a "
    "simple classroom classification project."
)
st.info(
    "This is an educational example about food-group variety, not nutrition "
    "or medical advice. Dietary needs differ from person to person."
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

st.subheader("Describe a sample plate")
st.caption("Enter approximate portions as percentages; they should total 100%.")

with st.form("plate_inputs"):
    vegetables = st.slider("Vegetables (%)", 0, 100, 30)
    fruit = st.slider("Fruit (%)", 0, 100, 10)
    whole_grains = st.slider("Whole grains (%)", 0, 100, 25)
    protein_foods = st.slider("Protein foods (%)", 0, 100, 20)
    other_foods = st.slider("Other foods (%)", 0, 100, 15)
    submitted = st.form_submit_button("Check food-group variety", type="primary")

if submitted:
    portions = {
        "vegetables_percent": vegetables,
        "fruit_percent": fruit,
        "whole_grains_percent": whole_grains,
        "protein_foods_percent": protein_foods,
        "other_foods_percent": other_foods,
    }
    if sum(portions.values()) != 100:
        st.error(f"These portions add up to {sum(portions.values())}%. Please adjust them to total 100%.")
    else:
        prediction = model_bundle["model"].predict(pd.DataFrame([portions]))[0]
        st.success(f"Model result: **{prediction}**")
        st.caption(
            "The result reflects patterns in generated examples; it is not "
            "a personalized assessment or recommendation."
        )

st.divider()
st.subheader("Training data")

if DATA_PATH.is_file():
    data = pd.read_csv(DATA_PATH)
    st.write(f"Synthetic examples used for training: {model_bundle['sample_count']}")
    st.dataframe(data.head(10), use_container_width=True)
    st.bar_chart(data["plate_check"].value_counts())
    st.caption(
        f"Held-out test accuracy on synthetic examples: {model_bundle['accuracy']:.1%}."
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")

st.caption("SDG 3: Good Health and Well-Being")
