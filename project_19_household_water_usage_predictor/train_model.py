"""Train and evaluate the synthetic household water-use regressor."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "water_usage_training_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "household_members",
    "showers_per_person_per_day",
    "average_shower_minutes",
    "shower_flow_liters_per_minute",
    "laundry_loads_per_week",
    "garden_watering_minutes_per_day",
    "garden_flow_liters_per_minute",
    "other_use_liters_per_person_per_day",
]
TARGET = "daily_water_liters"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training data not found at {DATA_PATH}. "
            "Run `python generate_data.py` first."
        )

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Training data is missing columns: {missing_columns}")
    if data[required_columns].isnull().any().any():
        raise ValueError("Training data contains empty values.")
    if len(data) < 10:
        raise ValueError("At least 10 examples are required to train and test.")

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
    )
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r_squared = r2_score(y_test, predictions)
    model_bundle = {
        "model": model,
        "features": FEATURES,
        "sample_count": int(len(data)),
        "training_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r_squared": float(r_squared),
        },
        "sklearn_version": sklearn.__version__,
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model_bundle, model_file)

    print(f"Training examples: {len(X_train)}")
    print(f"Held-out test examples: {len(X_test)}")
    print(f"Test MAE: {mae:,.1f} litres per day")
    print(f"Test RMSE: {rmse:,.1f} litres per day")
    print(f"Test R-squared: {r_squared:.3f}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect synthetic examples, not measured households.")


if __name__ == "__main__":
    main()
