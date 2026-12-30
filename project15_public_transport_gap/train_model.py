"""Train and evaluate a public transport service-gap classification model."""

import csv
import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "transport_gap_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "population_density",
    "stops_per_km2",
    "services_per_hour",
    "walk_minutes",
    "accessibility_score",
]
TARGET = "service_gap"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python generate_data.py` first."
        )

    with DATA_PATH.open(newline="", encoding="utf-8") as data_file:
        rows = list(csv.DictReader(data_file))

    features = pd.DataFrame(
        [{name: float(row[name]) for name in FEATURES} for row in rows]
    )
    targets = [row[TARGET] for row in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=15,
        stratify=targets,
    )

    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=9,
        random_state=15,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    bundle = {
        "model": model,
        "features": FEATURES,
        "sample_count": len(rows),
        "accuracy": float(accuracy),
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(bundle, model_file)

    print(f"Training examples: {len(X_train)} | Test examples: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.1%}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect synthetic teaching data, not real transport data.")


if __name__ == "__main__":
    main()
