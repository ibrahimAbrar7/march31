"""
Streamlit dashboard for the Diabetes Progression Estimator.

Run `streamlit run app.py`; the model is trained locally at startup.
"""

import pandas as pd
import streamlit as st
from sklearn.datasets import load_diabetes

from model_utils import build_model

FEATURE_DESCRIPTIONS = {
    "age": "Age index",
    "sex": "Sex index",
    "bmi": "Body mass index (BMI) index",
    "bp": "Blood pressure index",
    "s1": "Total cholesterol index",
    "s2": "Low-density lipoproteins (LDL) index",
    "s3": "High-density lipoproteins (HDL) index",
    "s4": "Total cholesterol / HDL ratio index",
    "s5": "Log of serum triglycerides index",
    "s6": "Blood sugar level index",
}

st.set_page_config(page_title="Diabetes Progression Estimator", page_icon="🩺")
st.title("🩺 Diabetes Progression Estimator")
st.caption("CBSE Class 12 AI (843) | SDG 3: Good Health and Well-Being")
st.write(
    "Explore how baseline health measurements relate to a diabetes disease "
    "progression score in a public teaching dataset."
)
st.warning(
    "Educational demonstration only."
)

dataset = load_diabetes(as_frame=True)
features = dataset.data
feature_names = list(features.columns)


@st.cache_resource
def load_model():
    model = build_model()
    model.fit(features, dataset.target)
    return model


model = load_model()

st.subheader("Estimate a progression score")
st.caption(
    "Dataset features are standardized indices, not values in familiar units. "
    "A score is a relative benchmark outcome from this dataset, not a probability."
)

with st.form("prediction_form"):
    values = {}
    columns = st.columns(2)
    for index, name in enumerate(feature_names):
        column = columns[index % 2]
        values[name] = column.slider(
            FEATURE_DESCRIPTIONS.get(name, name),
            min_value=float(features[name].min()),
            max_value=float(features[name].max()),
            value=float(features[name].mean()),
            step=0.01,
            help=f"Dataset field: {name}. Values use the dataset's standardized scale.",
        )
    submitted = st.form_submit_button("Estimate score", type="primary")

if submitted:
    input_data = pd.DataFrame([values], columns=feature_names)
    estimate = float(model.predict(input_data)[0])
    st.metric("Estimated progression score", f"{estimate:.1f}")
    st.caption(
        "The original dataset records a quantitative disease-progression measure "
        "one year after baseline. This estimate is for learning and demonstration."
    )

with st.expander("About the dataset and model"):
    st.write(
        "The app uses scikit-learn's built-in diabetes dataset (442 records and "
        "10 baseline variables). The outcome is a quantitative measure of "
        "disease progression one year after baseline, so this is a regression "
        "project—not a diabetes diagnosis classifier. The dataset features are "
        "standardized; their indices should not be interpreted as clinical units."
    )
    st.write(
        "The project connects to UN Sustainable Development Goal 3 "
        "(Good Health and Well-Being) by demonstrating how data analysis can "
        "support health research and awareness. It is not a clinical tool."
    )
    st.write(f"Dataset records: {len(features)} | Input features: {len(feature_names)}")
    st.write("Feature importance from the trained Random Forest:")
    importance = pd.Series(model.feature_importances_, index=feature_names)
    st.bar_chart(importance.sort_values(ascending=False))
