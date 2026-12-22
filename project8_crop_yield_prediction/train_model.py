"""Train a regression model on historical cereal-yield and weather data."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "crop_yield_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "country_code",
    "year",
    "annual_rainfall_mm",
    "average_temperature_c",
]
TARGET = "cereal_yield_kg_ha"
COUNTRY_FEATURE = ["country_code"]
NUMERIC_FEATURES = [
    "year",
    "annual_rainfall_mm",
    "average_temperature_c",
]
REQUIRED_COLUMNS = FEATURES + [TARGET, "country"]


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")
    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Dataset contains empty values; check the CSV.")
    if data["country_code"].nunique() < 2:
        raise ValueError("Training requires data from at least two countries.")

    latest_year = int(data["year"].max())
    test_start_year = latest_year - 4
    training_data = data[data["year"] < test_start_year]
    test_data = data[data["year"] >= test_start_year]
    if training_data.empty or test_data.empty:
        raise ValueError("Not enough years for a chronological train/test split.")

    preprocess = ColumnTransformer(
        transformers=[
            ("country", OneHotEncoder(handle_unknown="ignore"), COUNTRY_FEATURE),
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model.fit(training_data[FEATURES], training_data[TARGET])
    predictions = model.predict(test_data[FEATURES])
    actual_yield_t_ha = test_data[TARGET].to_numpy() / 1000
    predicted_yield_t_ha = predictions / 1000

    metrics = {
        "mae_t_ha": float(
            mean_absolute_error(actual_yield_t_ha, predicted_yield_t_ha)
        ),
        "rmse_t_ha": float(
            np.sqrt(mean_squared_error(actual_yield_t_ha, predicted_yield_t_ha))
        ),
        "r_squared": float(r2_score(actual_yield_t_ha, predicted_yield_t_ha)),
        "test_start_year": test_start_year,
        "training_rows": int(len(training_data)),
        "test_rows": int(len(test_data)),
        "countries": sorted(data["country"].unique().tolist()),
        "first_year": int(data["year"].min()),
        "last_year": latest_year,
    }

    model_bundle = {
        "model": model,
        "features": FEATURES,
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
        "data_source": {
            "yield": "World Bank indicator AG.YLD.CREL.KG",
            "weather": "NASA POWER PRECTOTCORR and T2M at country capital coordinates",
        },
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model_bundle, model_file)

    print(f"Loaded {len(data)} historical country-year rows.")
    print(f"Training rows: {len(training_data)}")
    print(
        f"Test rows: {len(test_data)} "
        f"(years {test_start_year}-{latest_year})"
    )
    print(f"Test MAE: {metrics['mae_t_ha']:.2f} tons/hectare")
    print(f"Test RMSE: {metrics['rmse_t_ha']:.2f} tons/hectare")
    print(f"Test R-squared: {metrics['r_squared']:.3f}")
    print(f"scikit-learn version: {sklearn.__version__}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
