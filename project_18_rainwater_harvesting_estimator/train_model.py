"""Train and evaluate the synthetic rainwater harvesting regressor."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "rainwater_training_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "roof_area_m2",
    "rainfall_mm",
    "effective_collection_factor",
]
TARGET = "harvestable_liters"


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

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
    )
    model = RandomForestRegressor(
        n_estimators=64,
        max_depth=10,
        min_samples_leaf=3,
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
    print(f"Test MAE: {mae:,.1f} litres")
    print(f"Test RMSE: {rmse:,.1f} litres")
    print(f"Test R-squared: {r_squared:.3f}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect the synthetic formula, not real-world accuracy.")


if __name__ == "__main__":
    main()
