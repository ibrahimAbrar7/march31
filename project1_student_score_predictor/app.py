
"""
app.py
--------------------------------------------------
NOVA | Student Exam Score Predictor
CBSE Class XII - Artificial Intelligence (843)

Run:
    streamlit run app.py

Make sure generate_data.py and train_model.py
have been executed before starting the application.
--------------------------------------------------
"""

import os
import pickle

import pandas as pd
import streamlit as st


# ==================================================
# CONFIGURATION
# ==================================================

MODEL_PATH = "model.pkl"
DATA_PATH = "data/student_data.csv"

st.set_page_config(
    page_title="NOVA | Student Exam Score Predictor",
    page_icon="📚",
    layout="wide",
)


# ==================================================
# PREMIUM NOVA DESIGN SYSTEM
# ==================================================

st.markdown(
    """
    <style>

    /* ----------------------------------------------
       COLOR SYSTEM
    ---------------------------------------------- */

    :root {
        --background: #090D19;
        --surface: #11182A;
        --surface-light: #172139;
        --surface-hover: #1C2842;

        --border: #293550;
        --border-light: #354362;

        --purple: #A99AFF;
        --purple-bright: #8D7BF5;
        --cyan: #75E5DF;

        --heading: #F4F3FF;
        --text: #C5CCE0;
        --muted: #8793AD;
    }

    /* ----------------------------------------------
       APPLICATION BACKGROUND
    ---------------------------------------------- */

    .stApp {
        background:
            radial-gradient(
                ellipse at 8% 0%,
                rgba(117, 98, 224, 0.15),
                transparent 33rem
            ),
            radial-gradient(
                ellipse at 96% 15%,
                rgba(65, 189, 190, 0.09),
                transparent 30rem
            ),
            #090D19;

        color: var(--text);

        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1240px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* ----------------------------------------------
       TOP NAVIGATION
    ---------------------------------------------- */

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 14px;

        padding-bottom: 1.45rem;
        margin-bottom: 1.8rem;

        border-bottom: 1px solid #242E47;
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }

    .brand-icon {
        display: flex;
        align-items: center;
        justify-content: center;

        width: 43px;
        height: 43px;

        border-radius: 13px;

        background: linear-gradient(
            145deg,
            #C1B5FF,
            #796BE2
        );

        color: #10152A;

        font-size: 1.35rem;
        font-weight: 900;

        box-shadow:
            0 5px 20px rgba(143, 124, 247, 0.23);
    }

    .brand-name {
        color: #F4F2FF;

        font-size: 1.05rem;
        font-weight: 850;
        letter-spacing: 0.17em;
    }

    .brand-subtitle {
        margin-top: 3px;

        color: #8792AF;

        font-size: 0.63rem;
        letter-spacing: 0.13em;
    }

    .topbar-tag {
        padding: 8px 14px;

        border: 1px solid #3B4262;
        border-radius: 30px;

        background: rgba(169, 154, 255, 0.07);

        color: #C3B9FF;

        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.06em;
    }

    /* ----------------------------------------------
       HERO SECTION
    ---------------------------------------------- */

    .hero {
        position: relative;
        overflow: hidden;

        padding: 2.9rem 3rem;
        margin-bottom: 2.3rem;

        border: 1px solid #3D3D69;
        border-radius: 23px;

        background:
            radial-gradient(
                circle at 85% 45%,
                rgba(110, 225, 216, 0.13),
                transparent 19rem
            ),
            linear-gradient(
                115deg,
                #171D39 0%,
                #28234F 53%,
                #194052 100%
            );

        box-shadow:
            0 20px 48px rgba(0, 0, 0, 0.22),
            inset 0 1px 0 rgba(255, 255, 255, 0.045);
    }

    .hero::before {
        content: "✳";

        position: absolute;

        right: 5%;
        top: 50%;

        transform: translateY(-50%);

        color: rgba(188, 181, 255, 0.075);

        font-size: clamp(10rem, 20vw, 16rem);
        font-weight: 900;

        pointer-events: none;
    }

    .hero-content {
        position: relative;
        z-index: 2;

        max-width: 760px;
    }

    .hero-label {
        display: flex;
        align-items: center;
        gap: 10px;

        color: #B8ACFF;

        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.17em;
        text-transform: uppercase;
    }

    .hero-label-line {
        display: inline-block;

        width: 26px;
        height: 2px;

        border-radius: 5px;

        background: #A99AFF;
    }

    .hero h1 {
        margin: 1.15rem 0 0.8rem;

        color: #FFFFFF;

        font-size: clamp(2.3rem, 5vw, 3.65rem);
        font-weight: 800;
        letter-spacing: -0.065em;
        line-height: 1.12;
    }

    .hero h1 span {
        color: #B2A4FF;
    }

    .hero-description {
        max-width: 590px;

        color: #BAC4DB;

        font-size: 0.96rem;
        line-height: 1.85;
    }

    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 9px;

        margin-top: 1.65rem;
    }

    .hero-chip {
        display: inline-block;

        padding: 7px 11px;

        border: 1px solid rgba(194, 194, 255, 0.18);
        border-radius: 7px;

        background: rgba(255, 255, 255, 0.055);

        color: #D7D7F4;

        font-size: 0.67rem;
        font-weight: 700;
        letter-spacing: 0.045em;
    }

    /* ----------------------------------------------
       SECTION HEADINGS
    ---------------------------------------------- */

    .section-label {
        margin-bottom: 8px;

        color: #A99AFF;

        font-size: 0.67rem;
        font-weight: 800;
        letter-spacing: 0.17em;
        text-transform: uppercase;
    }

    .section-title {
        color: #F0F1FF;

        font-size: 1.55rem;
        font-weight: 780;
        letter-spacing: -0.045em;
    }

    .section-description {
        margin-top: 7px;

        color: #8793AF;

        font-size: 0.85rem;
        line-height: 1.75;
    }

    .section-spacing {
        height: 18px;
    }

    /* ----------------------------------------------
       INPUT CARD
    ---------------------------------------------- */

    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #293650 !important;
        border-radius: 17px !important;

        background:
            linear-gradient(
                145deg,
                rgba(23, 32, 53, 0.98),
                rgba(15, 23, 40, 0.98)
            ) !important;

        box-shadow:
            0 9px 30px rgba(0, 0, 0, 0.13),
            inset 0 1px 0 rgba(255, 255, 255, 0.025) !important;

        transition:
            border-color 180ms ease,
            box-shadow 180ms ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #41466B !important;

        box-shadow:
            0 12px 32px rgba(0, 0, 0, 0.17) !important;
    }

    .card-kicker {
        color: #A99AFF;

        font-size: 0.67rem;
        font-weight: 800;
        letter-spacing: 0.15em;
    }

    .card-title {
        margin-top: 9px;
        margin-bottom: 6px;

        color: #F0F1FF;

        font-size: 1.15rem;
        font-weight: 760;
        letter-spacing: -0.03em;
    }

    .card-description {
        margin-bottom: 1.3rem;

        color: #8995B0;

        font-size: 0.78rem;
        line-height: 1.7;
    }

    /* ----------------------------------------------
       SLIDER LABELS
    ---------------------------------------------- */

    [data-testid="stWidgetLabel"] p {
        color: #D1D7EB !important;

        font-size: 0.84rem !important;
        font-weight: 650 !important;
    }

    /* ----------------------------------------------
       SLIDERS
    ---------------------------------------------- */

    [data-testid="stSlider"] {
        padding-top: 3px;
        padding-bottom: 13px;
    }

    [data-testid="stSlider"]
    [data-baseweb="slider"] > div > div {
        background: linear-gradient(
            90deg,
            #8070E8,
            #72DEDA
        ) !important;
    }

    [data-testid="stSlider"] [role="slider"] {
        background: #F7F5FF !important;

        border: 2px solid #A99AFF !important;

        box-shadow:
            0 2px 10px rgba(169, 154, 255, 0.25) !important;
    }

    [data-testid="stSlider"] [data-testid="stTickBar"] {
        background: #3C4660 !important;
    }

    /* ----------------------------------------------
       PREDICTION BUTTON
    ---------------------------------------------- */

    [data-testid="stButton"] {
        margin-top: 0.6rem;
    }

    [data-testid="stButton"] > button {
        min-height: 3.2rem;

        border: 1px solid #8877EB;
        border-radius: 11px;

        background: linear-gradient(
            105deg,
            #7767DF,
            #A18BF2
        );

        color: #FFFFFF;

        font-size: 0.91rem;
        font-weight: 800;
        letter-spacing: 0.025em;

        box-shadow:
            0 7px 20px rgba(129, 112, 232, 0.19);

        transition: all 180ms ease;
    }

    [data-testid="stButton"] > button:hover {
        border-color: #BDB0FF;

        background: linear-gradient(
            105deg,
            #8C7AF0,
            #B5A5FF
        );

        color: #FFFFFF;

        box-shadow:
            0 10px 26px rgba(129, 112, 232, 0.29);

        transform: translateY(-2px);
    }

    [data-testid="stButton"] > button:active {
        transform: translateY(0);
    }

    /* ----------------------------------------------
       PREDICTION RESULTS
    ---------------------------------------------- */

    [data-testid="stAlert"] {
        margin-top: 1rem;

        border: 1px solid #3A4663;
        border-radius: 12px;

        background: #172139;
    }

    [data-testid="stAlert"] p {
        color: #E8EAF8;

        font-size: 0.88rem;
        line-height: 1.7;
    }

    [data-testid="stAlert"] h1,
    [data-testid="stAlert"] h2,
    [data-testid="stAlert"] h3 {
        color: #F4F2FF !important;
    }

    /* ----------------------------------------------
       DATAFRAME
    ---------------------------------------------- */

    [data-testid="stDataFrame"] {
        overflow: hidden;

        border: 1px solid #303C58;
        border-radius: 12px;

        background: #121C30;

        box-shadow:
            0 5px 18px rgba(0, 0, 0, 0.11);
    }

    /* ----------------------------------------------
       CHART
    ---------------------------------------------- */

    [data-testid="stVegaLiteChart"],
    [data-testid="stArrowVegaLiteChart"] {
        overflow: hidden;

        border: 1px solid #303C58;
        border-radius: 13px;

        background: #131E32;
    }

    /* ----------------------------------------------
       DIVIDERS
    ---------------------------------------------- */

    [data-testid="stDivider"] {
        margin-top: 2.3rem;
        margin-bottom: 2rem;

        border-color: #29344E;
    }

    /* ----------------------------------------------
       FOOTER
    ---------------------------------------------- */

    .footer {
        padding-top: 1.6rem;
        margin-top: 2.8rem;

        border-top: 1px solid #27324A;

        text-align: center;
    }

    .footer-brand {
        color: #C2B7FF;

        font-size: 0.8rem;
        font-weight: 850;
        letter-spacing: 0.2em;
    }

    .footer-description {
        margin-top: 9px;

        color: #7885A1;

        font-size: 0.72rem;
        line-height: 1.9;
    }

    /* ----------------------------------------------
       RESPONSIVE DESIGN
    ---------------------------------------------- */

    @media (max-width: 850px) {

        [data-testid="stMainBlockContainer"] {
            padding: 1.3rem 1.1rem 2.5rem;
        }

        .hero {
            padding: 2.2rem;
        }

    }

    @media (max-width: 600px) {

        [data-testid="stMainBlockContainer"] {
            padding: 0.8rem 0.8rem 2rem;
        }

        .topbar {
            margin-bottom: 1.3rem;
        }

        .hero {
            padding: 1.7rem 1.35rem;
            border-radius: 17px;
        }

        .hero h1 {
            font-size: 2.3rem;
        }

        .hero-description {
            font-size: 0.85rem;
        }

        .hero-chip {
            font-size: 0.62rem;
        }

        .section-title {
            font-size: 1.3rem;
        }

        .brand-name {
            font-size: 0.91rem;
        }

        .brand-subtitle {
            font-size: 0.55rem;
        }

        .topbar-tag {
            font-size: 0.6rem;
        }

    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# TOP NAVIGATION
# ==================================================

st.markdown(
"""<div class="topbar">
<div class="brand">
<div class="brand-icon">N</div>
<div>
<div class="brand-name">NOVA</div>
<div class="brand-subtitle">ACADEMIC INTELLIGENCE</div>
</div>
</div>
<div class="topbar-tag">CBSE CLASS XII &nbsp; / &nbsp; AI 843</div>
</div>""",
    unsafe_allow_html=True,
)


# ==================================================
# HERO SECTION
# ==================================================

st.markdown(
"""<section class="hero">
<div class="hero-content">
<div class="hero-label">
<span class="hero-label-line"></span>
STUDENT PERFORMANCE ANALYTICS
</div>
<h1>
Predictive insights.<br>
<span>Smarter possibilities.</span>
</h1>
<div class="hero-description">
Explore how academic habits and lifestyle indicators
relate to examination performance through an interactive
machine learning prediction system.
</div>
<div class="hero-tags">
<span class="hero-chip">ARTIFICIAL INTELLIGENCE</span>
<span class="hero-chip">REGRESSION MODEL</span>
<span class="hero-chip">AI PROJECT CYCLE</span>
</div>
</div>
</section>""",
    unsafe_allow_html=True,
)


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model not found. Please run `python generate_data.py` "
        "then `python train_model.py` first."
    )
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


# ==================================================
# PREDICTION SECTION HEADING
# ==================================================

st.markdown(
"""<div class="section-label">01 / PREDICTION WORKSPACE</div>
<div class="section-title">Student Performance Predictor</div>
<div class="section-description">
Adjust the following academic and lifestyle parameters
to estimate a student's examination score using the
trained regression model.
</div>
<div class="section-spacing"></div>""",
    unsafe_allow_html=True,
)


# ==================================================
# INPUT SECTION
# ==================================================

with st.container(border=True):

    st.markdown(
"""<div class="card-kicker">STUDENT PARAMETERS</div>
<div class="card-title">Configure Academic Profile</div>
<div class="card-description">
Provide the student's study routine, attendance,
previous examination performance and sleep duration.
</div>""",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        hours_studied = st.slider(
            "Hours studied per day",
            0.0,
            10.0,
            4.0,
            0.5,
        )

        attendance_percent = st.slider(
            "Attendance (%)",
            50.0,
            100.0,
            80.0,
            1.0,
        )

    with col2:

        previous_score = st.slider(
            "Previous exam score",
            30.0,
            95.0,
            60.0,
            1.0,
        )

        sleep_hours = st.slider(
            "Average sleep (hours/night)",
            4.0,
            9.0,
            7.0,
            0.5,
        )

    st.markdown(
"""<div style="
border-top: 1px solid #2B3650;
padding-top: 12px;
margin-top: 5px;
color: #8793AD;
font-size: 0.73rem;
">
All four parameters are used by the trained
machine learning regression model.
</div>""",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="height: 10px;"></div>',
        unsafe_allow_html=True,
    )

    predict_button = st.button(
        "✦   Predict Exam Score",
        type="primary",
        use_container_width=True,
    )


# ==================================================
# PREDICTION LOGIC
# ==================================================

if predict_button:

    input_df = pd.DataFrame([{
        "hours_studied": hours_studied,
        "attendance_percent": attendance_percent,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
    }])

    prediction = model.predict(input_df)[0]

    prediction = max(0, min(100, prediction))

    st.success(
        f"### Predicted Exam Score: {prediction:.1f} / 100"
    )

    if prediction >= 85:

        st.info("Excellent predicted performance! 🌟")

    elif prediction >= 60:

        st.info("Good predicted performance. Keep it up!")

    else:

        st.warning(
            "Predicted performance suggests more study "
            "hours / better sleep could help."
        )


# ==================================================
# TRAINING DATA SECTION
# ==================================================

st.divider()

st.markdown(
"""<div class="section-label">02 / DATA EXPLORATION</div>
<div class="section-title">Training Data Overview</div>
<div class="section-description">
Explore the student records used to train
the machine learning regression model.
</div>
<div class="section-spacing"></div>""",
    unsafe_allow_html=True,
)


if os.path.exists(DATA_PATH):

    df = pd.read_csv(DATA_PATH)

    with st.container(border=True):

        st.markdown(
"""<div class="card-kicker">DATASET PREVIEW</div>
<div class="card-title">Student Training Records</div>
<div class="card-description">
A preview of the first ten records from the dataset.
</div>""",
            unsafe_allow_html=True,
        )

        st.write(
            f"Dataset size: {len(df)} student records"
        )

        st.dataframe(df.head(10))

        st.markdown(
"""<div style="
margin-top: 18px;
margin-bottom: 7px;
color: #ECECFF;
font-size: 1rem;
font-weight: 750;
">
Study Hours vs Examination Score
</div>
<div style="
margin-bottom: 12px;
color: #8995B0;
font-size: 0.77rem;
">
Relationship between students' study hours
and their examination scores.
</div>""",
            unsafe_allow_html=True,
        )

        st.scatter_chart(
            df,
            x="hours_studied",
            y="exam_score",
        )

else:

    st.info(
        "Run generate_data.py to see the training dataset here."
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown(
"""<div class="footer">
<div class="footer-brand">N O V A</div>
<div class="footer-description">
STUDENT EXAM SCORE PREDICTOR
<br>
CBSE CLASS XII · ARTIFICIAL INTELLIGENCE (843)
<br>
Machine Learning · Regression · AI Project Cycle
<br><br>
Built with Python and Streamlit
</div>
</div>""",
    unsafe_allow_html=True,
)
