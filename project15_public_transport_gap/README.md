# Public Transport Service-Gap Planner

A CBSE Class XII Artificial Intelligence project for Sustainable Development Goal 11:
Sustainable Cities and Communities.

The Streamlit app uses a small random-forest model to classify a synthetic
neighborhood as having a low, moderate, or high public transport service gap.

## Run

```powers
python generate_data.py
python train_model.py
streamlit run app.py
```

The dataset and labels are synthetic and are intended only for classroom
demonstration. The model must not be used for real transport planning,
funding, or accessibility decisions.
