"""Train and evaluate the synthetic food-waste estimation model."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from generate_data import FEATURES, TARGET


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "weekly_food_waste.csv"
MODEL_PATH = ROOT / "model.pkl"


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
    model = RandomForestRegressor(
        n_estimators=160,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    bundle = {
        "model": model,
        "features": FEATURES,
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(bundle, model_file)

    print(f"Training examples: {len(X_train)} | Test examples: {len(X_test)}")
    print(f"Mean absolute error: {mean_absolute_error(y_test, predictions):.2f} kg/week")
    print(f"R-squared: {r2_score(y_test, predictions):.3f}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect synthetic teaching data, not real-world accuracy.")


if __name__ == "__main__":
    main()
