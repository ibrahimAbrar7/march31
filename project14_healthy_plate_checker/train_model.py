"""Train and evaluate the synthetic healthy plate classification model."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "plate_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "vegetables_percent",
    "fruit_percent",
    "whole_grains_percent",
    "protein_foods_percent",
    "other_foods_percent",
]
TARGET = "plate_check"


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
        stratify=data[TARGET],
    )
    model = DecisionTreeClassifier(max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    bundle = {
        "model": model,
        "features": FEATURES,
        "sample_count": len(data),
        "accuracy": float(accuracy),
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(bundle, model_file)

    print(f"Training examples: {len(X_train)} | Test examples: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.1%}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect synthetic teaching data, not nutrition outcomes.")


if __name__ == "__main__":
    main()
