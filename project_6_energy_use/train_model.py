"""Generate teaching data and train a household energy-use model."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "household_members",
    "outdoor_temperature_c",
    "air_conditioner_hours",
    "heating_hours",
    "fan_hours",
    "lighting_hours",
    "other_appliance_hours",
    "weekend",
]
TARGET = "daily_energy_kwh"


def generate_synthetic_data(number_of_samples=1200, random_seed=42):
    """Create reproducible, illustrative household energy-use examples."""
    random_generator = np.random.default_rng(random_seed)
    data = pd.DataFrame(
        {
            "household_members": random_generator.integers(
                1, 8, number_of_samples
            ),
            "outdoor_temperature_c": random_generator.uniform(
                0, 45, number_of_samples
            ),
            "air_conditioner_hours": random_generator.uniform(
                0, 12, number_of_samples
            ),
            "heating_hours": random_generator.uniform(
                0, 10, number_of_samples
            ),
            "fan_hours": random_generator.uniform(0, 16, number_of_samples),
            "lighting_hours": random_generator.uniform(
                3, 12, number_of_samples
            ),
            "other_appliance_hours": random_generator.uniform(
                1, 14, number_of_samples
            ),
            "weekend": random_generator.integers(0, 2, number_of_samples),
        }
    )

    cooling_load = np.maximum(0, data["outdoor_temperature_c"] - 24) * 0.10
    heating_load = np.maximum(0, 18 - data["outdoor_temperature_c"]) * 0.12
    random_variation = random_generator.normal(0, 1.3, number_of_samples)

    data[TARGET] = (
        1.2
        + data["household_members"] * 0.65
        + data["air_conditioner_hours"] * 0.85
        + data["heating_hours"] * 0.9
        + data["fan_hours"] * 0.12
        + data["lighting_hours"] * 0.1
        + data["other_appliance_hours"] * 0.45
        + data["weekend"] * 0.45
        + cooling_load
        + heating_load
        + random_variation
    ).clip(lower=2)

    data[FEATURES] = data[FEATURES].round(2)
    data[TARGET] = data[TARGET].round(2)
    return data


def main():
    data = generate_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
    )

    model = RandomForestRegressor(
        n_estimators=160,
        max_depth=14,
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
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "r_squared": float(r_squared),
            "mean_daily_energy_kwh": float(data[TARGET].mean()),
            "sample_count": int(len(data)),
        },
        "sklearn_version": sklearn.__version__,
        "data_source": "Locally generated synthetic educational examples",
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model_bundle, model_file)

    print(f"Generated {len(data)} synthetic examples.")
    print(f"Test MAE: {mae:.2f} kWh/day")
    print(f"Test RMSE: {rmse:.2f} kWh/day")
    print(f"Test R-squared: {r_squared:.3f}")
    print(f"Model saved to {MODEL_PATH}")
    print(f"scikit-learn version: {sklearn.__version__}")


if __name__ == "__main__":
    main()
