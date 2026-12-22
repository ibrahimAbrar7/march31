"""A classroom recycling sorting guide using a small classification model."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st

from generate_data import MATERIALS


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "sorting_data.csv"
MODEL_PATH = ROOT / "model.pkl"

st.set_page_config(
    page_title="Recycling Sorting Guide",
    page_icon="♻️",
    layout="centered",
)

st.title("Recycling Sorting Guide")
st.write(
    "Choose an item's main material and check whether it has food residue "
    "to get an illustrative bin suggestion from a trained model."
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

with st.form("sorting_inputs"):
    material = st.selectbox("Main material", MATERIALS)
    has_food_residue = st.checkbox("The item has food residue")
    submitted = st.form_submit_button("Suggest a bin", type="primary")

if submitted:
    item = {
        "material": material,
        "has_food_residue": "True" if has_food_residue else "False",
    }
    suggested_bin = model_bundle["model"].predict(pd.DataFrame([item]))[0]
    st.success(f"Suggested bin: **{suggested_bin}**")
    st.caption(
        "This is a classroom demonstration. Local recycling rules vary, so "
        "check your area's guidance before disposing of an item."
    )

st.divider()
st.subheader("Training data")

if DATA_PATH.is_file():
    data = pd.read_csv(DATA_PATH)
    st.write(f"Generated examples used for training: {model_bundle['sample_count']}")
    st.dataframe(data.head(10), use_container_width=True)
    st.bar_chart(data["suggested_bin"].value_counts())
    st.caption(
        f"Test accuracy on a held-out synthetic sample: "
        f"{model_bundle['accuracy']:.1%}. This score does not measure "
        "real-world sorting accuracy."
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")

st.caption("SDG 12: Responsible Consumption and Production")
