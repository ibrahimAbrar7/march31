"""A classroom food-waste planner connected to UN Sustainable Development Goal 12."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
DATA_PATH = ROOT / "data" / "weekly_food_waste.csv"
FEATURES = [
    "household_size",
    "meals_cooked_per_week",
    "meal_plan_days",
    "leftovers_reused_per_week",
    "fresh_items_bought_per_week",
    "storage_habit_score",
]

st.set_page_config(
    page_title="The Kitchen Ledger | SDG 12",
    page_icon="🥕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --paper: #f5f0e5;
        --ink: #25372d;
        --muted: #687365;
        --leaf: #526b42;
        --tomato: #bd583d;
        --line: #ded7c9;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stSidebar"] {
        background: #e9e3d5;
        border-right: 1px solid var(--line);
    }
    h1, h2, h3 { color: var(--ink) !important; font-family: Georgia, serif; }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
    .masthead {
        display: flex; justify-content: space-between; align-items: flex-end;
        gap: 1rem; padding-bottom: 1rem; margin-bottom: 1.6rem;
        border-bottom: 1px solid var(--line);
    }
    .eyebrow {
        color: var(--tomato); font-size: .72rem; font-weight: 800;
        letter-spacing: .16em; text-transform: uppercase;
    }
    .masthead h1 { margin: .25rem 0; font-size: clamp(2.4rem, 5vw, 4rem); }
    .issue {
        color: var(--leaf); font: 700 .75rem Georgia, serif;
        letter-spacing: .08em; text-align: right; text-transform: uppercase;
    }
    .note {
        padding: 1.25rem 1.4rem; border-left: 5px solid var(--tomato);
        background: #fffaf0; color: var(--ink); font: 1.08rem/1.6 Georgia, serif;
    }
    .result-number {
        color: var(--leaf); font: 700 clamp(3rem, 7vw, 5.2rem)/1 Georgia, serif;
        letter-spacing: -.06em;
    }
    .result-unit { color: var(--muted); font-size: 1rem; }
    .small-label {
        color: var(--tomato); font-size: .7rem; font-weight: 800;
        letter-spacing: .14em; text-transform: uppercase;
    }
    .action-card {
        min-height: 132px; padding: 1rem 1.1rem;
        border: 1px solid var(--line); background: #fffaf0;
    }
    .action-card strong { color: var(--ink); font-family: Georgia, serif; }
    div[data-testid="stMetric"] {
        padding: 1rem; border: 1px solid var(--line); background: #fffaf0;
    }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] { color: var(--leaf); }
    button[data-baseweb="tab"] { color: var(--ink); }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file() or not DATA_PATH.is_file():
    st.error(
        "The model or teaching dataset is missing. In this folder, run "
        "`python generate_data.py` and then `python train_model.py`."
    )
    st.stop()

try:
    with MODEL_PATH.open("rb") as model_file:
        model_bundle = pickle.load(model_file)
except (EOFError, ImportError, TypeError, ValueError, pickle.UnpicklingError) as error:
    st.error(
        "The saved model could not be loaded. Retrain it in this Python "
        f"environment with `python train_model.py`. Details: {error}"
    )
    st.stop()

if model_bundle.get("sklearn_version") != sklearn.__version__:
    st.error(
        "This model was trained with a different scikit-learn version. "
        "Run `python train_model.py` in this environment, then restart the app."
    )
    st.stop()

dataset = pd.read_csv(DATA_PATH)

with st.sidebar:
    st.markdown('<div class="small-label">Your kitchen, this week</div>', unsafe_allow_html=True)
    st.title("A few habits")
    st.caption("Adjust the sliders to make a simple weekly profile.")
    household_size = st.slider("People at home", 1, 8, 3)
    meals_cooked = st.slider("Meals cooked at home", 3, 21, 14)
    meal_plan_days = st.slider("Days planned ahead", 0, 7, 3)
    leftovers_reused = st.slider("Leftover portions reused", 0, 14, 4)
    fresh_items = st.slider("Fresh items bought", 0, 25, 10)
    storage_score = st.slider(
        "How well food is stored", 1, 5, 3,
        help="1 = often forgotten or stored poorly; 5 = usually labelled and stored well.",
    )
    st.caption("This is an educational estimate based on synthetic examples.")

st.markdown(
    """
    <div class="masthead">
      <div>
        <div class="eyebrow">A practical SDG 12 kitchen journal</div>
        <h1>The Kitchen Ledger</h1>
      </div>
      <div class="issue">Issue 03<br>Less waste, more care</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="note">Small weekly habits add up. Sketch your routine, '
    'see what the classroom model estimates, and choose one change to try.</div>',
    unsafe_allow_html=True,
)
st.write("")

input_data = pd.DataFrame(
    [[household_size, meals_cooked, meal_plan_days, leftovers_reused, fresh_items, storage_score]],
    columns=FEATURES,
)
estimate = max(0.0, float(model_bundle["model"].predict(input_data)[0]))
monthly_estimate = estimate * 4.33
synthetic_median = float(dataset["weekly_food_waste_kg"].median())

estimate_tab, action_tab, about_tab = st.tabs(
    ["This week's estimate", "Choose one small action", "How this works"]
)

with estimate_tab:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown('<div class="small-label">Your model estimate</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-number">{estimate:.1f} '
            '<span class="result-unit">kg / week</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("An illustrative estimate for the household profile you entered.")
        st.metric("Simple monthly equivalent", f"{monthly_estimate:.1f} kg")
    with right:
        st.markdown("#### A reference from the generated dataset")
        comparison = pd.DataFrame(
            {"kg / week": [estimate, synthetic_median]},
            index=["Your estimate", "Synthetic-data median"],
        )
        st.bar_chart(comparison, color="#526b42")
        st.caption("The median is from generated classroom data—not a real-world benchmark.")

with action_tab:
    if meal_plan_days <= 2:
        action_title = "Plan a few meals before shopping"
        action_text = "Choose three meals for the next few days and check your fridge before making a list."
    elif leftovers_reused <= 3:
        action_title = "Give leftovers a visible place"
        action_text = "Keep a labelled 'eat next' shelf and add one leftover meal to your plan."
    elif storage_score <= 2:
        action_title = "Make food easier to find"
        action_text = "Store soon-to-use items where you can see them and label opened containers."
    elif fresh_items >= 18:
        action_title = "Buy fresh food in smaller batches"
        action_text = "Try buying the most perishable items for just a few days at a time."
    else:
        action_title = "Keep the routine going"
        action_text = "Use your plan and leftovers first; notice which items still get forgotten."

    st.markdown('<div class="small-label">One idea for next week</div>', unsafe_allow_html=True)
    st.subheader(action_title)
    st.markdown(
        f'<div class="action-card"><strong>Try this:</strong><br>{action_text}</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.info("Pick one action that feels realistic. The app does not score or judge your household.")

with about_tab:
    st.subheader("A learning model, not a measuring device")
    st.write(
        "The project demonstrates regression using generated household examples. "
        "It does not use real food-waste measurements, and its estimate should not "
        "be treated as a measured footprint or a promise of how much waste a habit will prevent."
    )
    st.write(
        "**SDG 12 — Responsible Consumption and Production** encourages more "
        "sustainable patterns of consumption and production. This small project "
        "uses meal planning, storage, and leftovers as classroom discussion prompts."
    )
    importance = pd.Series(
        model_bundle["model"].feature_importances_,
        index=FEATURES,
        name="Relative model importance",
    ).sort_values(ascending=False)
    st.markdown("#### Which inputs influenced this model?")
    st.bar_chart(importance, color="#bd583d")
    st.caption("Importance describes this fitted model; it does not prove cause and effect.")

st.divider()
st.caption("THE KITCHEN LEDGER · CBSE CLASS XII ARTIFICIAL INTELLIGENCE · SDG 12")
