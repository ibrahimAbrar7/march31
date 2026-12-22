"""Train and evaluate the synthetic beach litter regression model."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "beach_litter_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = ["daily_visitors", "public_bins", "cleanup_days_per_week"]
TARGET = "estimated_litter_items_per_week"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python generate_data.py` first."
        )

    data = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=0.2,
        random_state=42,
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r_squared = r2_score(y_test, predictions)

    bundle = {
        "model": model,
        "features": FEATURES,
        "sample_count": len(data),
        "mean_absolute_error": float(mae),
        "root_mean_squared_error": float(rmse),
        "r_squared": float(r_squared),
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(bundle, model_file)

    print(f"Training examples: {len(X_train)} | Test examples: {len(X_test)}")
    print(f"Test mean absolute error: {mae:.1f} litter items/week")
    print(f"Test root mean squared error: {rmse:.1f} litter items/week")
    print(f"Test R-squared: {r_squared:.3f}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect synthetic teaching data, not real-world accuracy.")


if __name__ == "__main__":
    main()
