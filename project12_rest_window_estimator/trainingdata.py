"""Train a small regression model from rest_data.csv."""

import csv
import pickle
from pathlib import Path

import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "rest_data.csv"
MODEL_PATH = ROOT / "model.pkl"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python generate_data.py` first."
        )

    with DATA_PATH.open(newline="", encoding="utf-8") as data_file:
        rows = list(csv.DictReader(data_file))

    features = [
        [float(row["hours_in_bed"]), float(row["wakeups"])]
        for row in rows
    ]
    targets = [float(row["estimated_sleep_hours"]) for row in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=42,
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    bundle = {
        "model": model,
        "sample_count": len(rows),
        "mean_absolute_error": float(mean_absolute_error(y_test, predictions)),
        "r_squared": float(r2_score(y_test, predictions)),
        "sklearn_version": sklearn.__version__,
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(bundle, model_file)

    print(f"Training examples: {len(X_train)} | Test examples: {len(X_test)}")
    print(f"Test mean absolute error: {bundle['mean_absolute_error']:.2f} hours")
    print(f"Test R-squared: {bundle['r_squared']:.3f}")
    print(f"Model saved at {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
    print("Metrics reflect synthetic data only.")


if __name__ == "__main__":
    main()
