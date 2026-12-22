"""Streamlit demo for the SDG 2 cereal-yield prediction project."""

import math
import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "crop_yield_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "country_code",
    "year",
    "annual_rainfall_mm",
    "average_temperature_c",
]

st.set_page_config(
    page_title="Crop Yield Prediction | SDG 2",
    page_icon="🌾",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f3f8f2 0%, #ffffff 48%);
        color: #1f2937;
    }
    .stApp p, .stApp h2, .stApp h3,
    .stApp [data-testid="stMarkdownContainer"] {
        color: #1f2937;
    }
    .stApp [data-testid="stWidgetLabel"] p {
        color: #1f2937 !important;
    }
    .hero {
        padding: 1.8rem 2rem;
        margin: 0.4rem 0 1.3rem 0;
        border-radius: 20px;
        color: #ffffff;
        background: linear-gradient(120deg, #14532d, #25834e 65%, #75a94b);
    }
    .hero h1 { color: #ffffff; margin: 0.25rem 0 0.4rem; }
    .hero p { color: #e9f4e8; margin: 0; font-size: 1.05rem; }
    .yield-result {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        background: #e8f5e9;
        border-left: 5px solid #25834e;
        color: #14532d !important;
        font-size: 1.35rem;
        font-weight: 700;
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
      <strong>CBSE Class XII Artificial Intelligence · SDG 2</strong>
      <h1>Smart Crop Yield Prediction System</h1>
      <p>Explore how historical cereal yields and weather patterns can be used
      to estimate yield in tons per hectare.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Educational demonstration only. This model predicts country-level cereal "
    "yield, not an individual farm's harvest. It is not agronomic advice or a "
    "guarantee of future production."
)

if not DATA_PATH.is_file():
    st.error("Historical dataset not found. Keep crop_yield_data.csv in this folder.")
    st.stop()
if not MODEL_PATH.is_file():
    st.error("Trained model not found. Run `python train_model.py` in this folder.")
    st.stop()

data = pd.read_csv(DATA_PATH)
try:
    with MODEL_PATH.open("rb") as model_file:
        model_bundle = pickle.load(model_file)
except (EOFError, ImportError, TypeError, ValueError) as error:
    st.error(
        "The saved model could not be loaded. Use the same Python environment "
        "for training and running the app, then run `python train_model.py` "
        f"again. Details: {error}"
    )
    st.stop()

model_version = model_bundle.get("sklearn_version")
if model_version and model_version != sklearn.__version__:
    st.error(
        f"Model version mismatch: it was trained with scikit-learn "
        f"{model_version}, but this app uses {sklearn.__version__}. "
        "Run `python train_model.py` in this environment to retrain."
    )
    st.stop()

country_names = (
    data[["country_code", "country"]]
    .drop_duplicates()
    .sort_values("country")
    .set_index("country_code")["country"]
    .to_dict()
)

st.subheader("Enter historical weather conditions")
st.caption(
    "Choose a country and year, then enter annual rainfall and average "
    "temperature. Keep values within the ranges shown in the historical data."
)

selected_country = st.selectbox(
    "Country",
    options=list(country_names),
    format_func=lambda code: country_names[code],
)
country_history = data[data["country_code"] == selected_country].sort_values("year")
latest_record = country_history.iloc[-1]
earliest_year = int(data["year"].min())
latest_year = int(data["year"].max())
minimum_rainfall = 0.0
maximum_rainfall = max(5000.0, float(data["annual_rainfall_mm"].max()))
minimum_temperature = min(-10.0, float(data["average_temperature_c"].min()))
maximum_temperature = max(45.0, float(data["average_temperature_c"].max()))

with st.form("yield_inputs"):
    first_column, second_column = st.columns(2)
    with first_column:
        year = st.number_input(
            "Year",
            min_value=earliest_year,
            max_value=latest_year,
            value=int(latest_record["year"]),
            step=1,
        )
        annual_rainfall = st.number_input(
            "Annual rainfall (mm)",
            min_value=minimum_rainfall,
            max_value=maximum_rainfall,
            value=float(latest_record["annual_rainfall_mm"]),
            step=10.0,
        )
    with second_column:
        average_temperature = st.number_input(
            "Average temperature (°C)",
            min_value=minimum_temperature,
            max_value=maximum_temperature,
            value=float(latest_record["average_temperature_c"]),
            step=0.1,
        )

    submitted = st.form_submit_button(
        "Estimate cereal yield", type="primary", width="stretch"
    )

if submitted:
    user_values = {
        "year": float(year),
        "annual_rainfall_mm": float(annual_rainfall),
        "average_temperature_c": float(average_temperature),
    }
    invalid_values = [
        name for name, value in user_values.items() if not math.isfinite(value)
    ]

    if invalid_values:
        st.error("Please enter valid numeric values for all weather inputs.")
    else:
        input_row = pd.DataFrame(
            [
                {
                    "country_code": selected_country,
                    "year": int(year),
                    "annual_rainfall_mm": float(annual_rainfall),
                    "average_temperature_c": float(average_temperature),
                }
            ],
            columns=FEATURES,
        )
        estimated_yield_t_ha = float(
            model_bundle["model"].predict(input_row)[0] / 1000
        )
        st.markdown(
            f'<div class="yield-result">Estimated cereal yield: '
            f'{estimated_yield_t_ha:.2f} tons per hectare</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "This is a model estimate based on historical country-level data. "
            "Actual yields depend on many factors not included here."
        )

st.divider()
left_column, right_column = st.columns([1.2, 1])
with left_column:
    st.subheader("Yield history for the selected country")
    chart_data = country_history.assign(
        yield_t_ha=country_history["cereal_yield_kg_ha"] / 1000
    ).set_index("year")[["yield_t_ha"]]
    chart_data.columns = ["Cereal yield (tons/hectare)"]
    st.line_chart(chart_data)
with right_column:
    st.subheader("Model evaluation")
    metrics = model_bundle["metrics"]
    st.write(
        f"Algorithm: Random Forest Regression  \n"
        f"Test period: {metrics['test_start_year']}–{metrics['last_year']}"
    )
    st.write(
        f"Test MAE: {metrics['mae_t_ha']:.2f} tons/hectare  \n"
        f"Test RMSE: {metrics['rmse_t_ha']:.2f} tons/hectare"
    )
    st.caption(
        "Evaluation uses later years withheld from training. Scores summarize "
        "this dataset only; they do not establish farm-level accuracy."
    )

with st.expander("Data sources and limitations"):
    st.markdown(
        """
        - **Yield:** World Bank indicator `AG.YLD.CREL.KG`, cereal yield in
          kilograms per hectare. The displayed value is converted to
          tons per hectare. The target is cereals as a group, not a selected
          individual crop such as rice or wheat.
        - **Weather:** NASA POWER monthly parameters `PRECTOTCORR` and `T2M`,
          summarized into annual rainfall and average temperature at each
          country's capital coordinates.
        - **Scope:** The bundled CSV contains matched country-year observations
          for 12 countries from 1990–2022. Capital weather is only a rough
          proxy for a whole country; these national averages do not represent
          a specific farm, district, or field.
        - **Use:** The result is a classroom demonstration for SDG 2 (Zero
          Hunger), not an operational harvest forecast or farming advice.
        """
    )
    st.write(f"Dataset rows: {len(data):,} | Countries: {len(country_names)}")
