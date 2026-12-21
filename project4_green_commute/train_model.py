"""Generate small synthetic commute examples and train the estimator."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "one_way_distance_km",
    "commute_days_per_week",
    "emission_factor",
]
MODE_FACTORS = [0.0, 0.041, 0.089, 0.192, 0.096, 0.064, 0.048, 0.0384]


def generate_synthetic_data(number_of_samples=1800, random_seed=42):
    """Create reproducible examples using illustrative per-km factors."""
    rng = np.random.default_rng(random_seed)
    data = pd.DataFrame(
        {
            "one_way_distance_km": rng.uniform(1, 50, number_of_samples),
            "commute_days_per_week": rng.integers(1, 8, number_of_samples),
            "emission_factor": rng.choice(MODE_FACTORS, number_of_samples),
        }
    )
    round_trip_distance = data["one_way_distance_km"] * 2
    data["weekly_emissions_kg"] = (
        round_trip_distance
        * data["commute_days_per_week"]
        * data["emission_factor"]
    )
    nonzero_modes = data["emission_factor"] > 0
    data.loc[nonzero_modes, "weekly_emissions_kg"] += rng.normal(
        0, 0.04, nonzero_modes.sum()
    )
    data["weekly_emissions_kg"] = data["weekly_emissions_kg"].clip(lower=0).round(2)
    return data


def main():
    data = generate_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data["weekly_emissions_kg"],
        test_size=0.2,
        random_state=42,
    )
    model = HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.1,
        min_samples_leaf=3,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    bundle = {
        "model": model,
        "features": FEATURES,
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r_squared": float(r2_score(y_test, predictions)),
        "sample_count": len(data),
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(bundle, model_file)

    print(f"Generated and trained on {len(data)} synthetic commute examples.")
    print(f"Test MAE: {bundle['mae']:.2f} kg CO2e/week")
    print(f"Test R-squared: {bundle['r_squared']:.3f}")
    print(f"Model saved to {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
    print("Illustrative classroom data only; not a verified emissions assessment.")


if __name__ == "__main__":
    main()
