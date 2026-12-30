"""Train and evaluate the synthetic school noise demonstration classifier."""

import pickle
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "synthetic_noise_training_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = ["sound_level_db"]
TARGET = "noise_category"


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
        stratify=data[TARGET],
    )
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    model_bundle = {
        "model": model,
        "features": FEATURES,
        "sample_count": int(len(data)),
        "training_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "accuracy": float(accuracy),
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model_bundle, model_file)

    print(f"Training examples: {len(X_train)}")
    print(f"Held-out test examples: {len(X_test)}")
    print(f"Test accuracy on synthetic examples: {accuracy:.1%}")
    print(f"Model saved to {MODEL_PATH}")
    print("Metrics reflect the generated labeling rule only.")


if __name__ == "__main__":
    main()
