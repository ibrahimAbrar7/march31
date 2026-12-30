"""Log school sound-level observations and demonstrate noise classification."""

from datetime import date, datetime, time
import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "synthetic_noise_training_data.csv"
MODEL_PATH = ROOT / "model.pkl"
CSV_COLUMNS = ["timestamp", "location", "sound_level_db"]

st.set_page_config(
    page_title="School Noise Monitor",
    page_icon="🔈",
    layout="centered",
)

st.title("School Noise Monitor")
st.write(
    "Record sound-level readings around a school and explore how they vary "
    "by place and time. The project is an observation and data-visualization "
    "tool, not a medical assessment."
)
st.info(
    "Use a separate sound-level meter or meter app and record only the "
    "decibel reading. This app does not access the microphone or record audio. "
    "Phone readings are approximate."
)
st.caption(
    "SDG 11: Sustainable Cities and Communities — an educational look at "
    "the local environment. It does not measure SDG progress."
)

if not MODEL_PATH.is_file():
    st.error(
        "The trained demonstration model is missing. Run "
        "`python generate_data.py` and then `python train_model.py` "
        "in this project folder."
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

if "noise_readings" not in st.session_state:
    st.session_state["noise_readings"] = []

st.subheader("Try the classifier")
st.caption(
    "This separate demonstration model was trained on generated examples. "
    "Its categories are based on project-defined thresholds, not an official "
    "noise standard."
)
with st.form("classifier_demo_form"):
    demo_level = st.number_input(
        "Example sound level for classification (dB)",
        min_value=30.0,
        max_value=100.0,
        value=55.0,
        step=0.5,
    )
    classify_level = st.form_submit_button("Classify example sound level")

if classify_level:
    prediction = model_bundle["model"].predict(
        pd.DataFrame(
            [{"sound_level_db": demo_level}],
            columns=model_bundle["features"],
        )
    )[0]
    st.success(f"Demonstration category: **{prediction}**")
    st.caption(
        "The category reproduces the project's synthetic labeling rule. "
        "It is not a safety, legal, or health assessment."
    )

st.subheader("Add a sound-level observation")
with st.form("noise_reading_form"):
    location = st.text_input("Location", placeholder="For example, library entrance")
    measured_date = st.date_input("Date", value=date.today())
    measured_time = st.time_input("Time", value=time())
    sound_level = st.number_input(
        "Sound level (dB)",
        min_value=0.0,
        max_value=140.0,
        value=50.0,
        step=0.5,
        help="Use the same meter setting for every observation.",
    )
    add_reading = st.form_submit_button("Add reading", type="primary")

if add_reading:
    if not location.strip():
        st.error("Enter a location before adding the reading.")
    else:
        measured_at = datetime.combine(measured_date, measured_time)
        st.session_state["noise_readings"].append(
            {
                "timestamp": measured_at.isoformat(timespec="minutes"),
                "location": location.strip(),
                "sound_level_db": float(sound_level),
            }
        )
        st.success("Reading added to this session.")

st.subheader("Load or save readings")
st.caption(
    "Readings entered here stay in this browser session. Download a CSV to "
    "keep them, or load a CSV later to review a saved log."
)
template = pd.DataFrame(columns=CSV_COLUMNS).to_csv(index=False).encode("utf-8")
st.download_button(
    "Download CSV template",
    data=template,
    file_name="school_noise_readings_template.csv",
    mime="text/csv",
)

uploaded_file = st.file_uploader("Load a readings CSV", type=["csv"])
if st.button("Import and replace this session's log"):
    if uploaded_file is None:
        st.error("Choose a CSV file first.")
    else:
        try:
            imported = pd.read_csv(uploaded_file)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read the CSV: {error}")
        else:
            missing_columns = [column for column in CSV_COLUMNS if column not in imported.columns]
            if missing_columns:
                st.error(
                    "The CSV is missing required columns: "
                    + ", ".join(missing_columns)
                )
            else:
                parsed_timestamps = pd.to_datetime(
                    imported["timestamp"], errors="coerce"
                )
                locations = imported["location"].astype("string").str.strip()
                levels = pd.to_numeric(imported["sound_level_db"], errors="coerce")

                if parsed_timestamps.isna().any():
                    st.error("Every timestamp must contain a valid date and time.")
                elif locations.isna().any() or locations.eq("").any():
                    st.error("Every reading must have a non-empty location.")
                elif levels.isna().any() or not levels.between(0, 140).all():
                    st.error("Sound levels must be numbers from 0 to 140 dB.")
                else:
                    clean_data = pd.DataFrame(
                        {
                            "timestamp": parsed_timestamps.dt.strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "location": locations,
                            "sound_level_db": levels.astype(float),
                        }
                    )
                    st.session_state["noise_readings"] = clean_data.to_dict(
                        orient="records"
                    )
                    st.success(f"Loaded {len(clean_data)} readings.")

readings = pd.DataFrame(
    st.session_state["noise_readings"],
    columns=CSV_COLUMNS,
)

st.subheader("Explore the readings")
if readings.empty:
    st.info("Add a reading or load a CSV to see summaries and charts.")
else:
    readings["timestamp"] = pd.to_datetime(readings["timestamp"])
    average_reading = readings["sound_level_db"].mean()
    peak_reading = readings["sound_level_db"].max()
    location_count = readings["location"].nunique()

    average_column, peak_column, locations_column = st.columns(3)
    average_column.metric("Average observed level", f"{average_reading:.1f} dB")
    peak_column.metric("Highest observed level", f"{peak_reading:.1f} dB")
    locations_column.metric("Locations logged", str(location_count))

    use_reference = st.checkbox(
        "Compare readings with a reference level I provide",
        help=(
            "Choose a reference from applicable local or school guidance. "
            "There is no universal threshold selected by this app."
        ),
    )
    if use_reference:
        reference_level = st.number_input(
            "Your reference level (dB)",
            min_value=0.0,
            max_value=140.0,
            value=55.0,
            step=0.5,
            help="The initial value is only a placeholder, not a standard or safety limit.",
        )
        above_reference = int(
            (readings["sound_level_db"] > reference_level).sum()
        )
        st.metric("Readings above your reference", above_reference)
        st.caption(
            "This comparison is not a safety determination. Noise guidance "
            "depends on context, measurement method, and exposure duration."
        )

    st.markdown("**Average reading by location**")
    location_averages = (
        readings.groupby("location", as_index=False)["sound_level_db"]
        .mean()
        .sort_values("sound_level_db", ascending=False)
    )
    st.bar_chart(location_averages, x="location", y="sound_level_db")

    st.markdown("**Readings over time**")
    time_series = (
        readings.groupby("timestamp", as_index=False)["sound_level_db"]
        .mean()
        .sort_values("timestamp")
        .set_index("timestamp")
    )
    st.line_chart(time_series)

    st.markdown("**Observation log**")
    display_data = readings.sort_values("timestamp", ascending=False).copy()
    display_data["timestamp"] = display_data["timestamp"].dt.strftime(
        "%Y-%m-%d %H:%M"
    )
    st.dataframe(display_data, hide_index=True, width="stretch")

    csv_data = readings.assign(
        timestamp=readings["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    )[CSV_COLUMNS].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download current readings",
        data=csv_data,
        file_name="school_noise_readings.csv",
        mime="text/csv",
    )

st.caption(
    "Collect observations consistently, avoid recording conversations, and "
    "do not present individual readings as proof of health effects."
)

st.subheader("Synthetic training data and model evaluation")
if DATA_PATH.is_file():
    training_data = pd.read_csv(DATA_PATH)
    st.write(
        f"Generated examples: {model_bundle['sample_count']} | "
        f"Training examples: {model_bundle['training_count']} | "
        f"Held-out test examples: {model_bundle['test_count']}"
    )
    st.metric(
        "Held-out accuracy on synthetic examples",
        f"{model_bundle['accuracy']:.1%}",
    )
    st.dataframe(training_data.head(10), hide_index=True, width="stretch")
    st.bar_chart(training_data["noise_category"].value_counts())
    st.caption(
        "This accuracy measures agreement with the generated rule only. "
        "It does not show real-world noise-classification performance."
    )
else:
    st.info("Run `python generate_data.py` to create the training data.")
