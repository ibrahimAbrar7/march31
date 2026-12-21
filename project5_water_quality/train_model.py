"""Train a Random Forest model on the synthetic water-quality dataset."""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "water_quality_data.csv"
MODEL_PATH = ROOT / "model.pkl"
FEATURES = [
    "ph",
    "hardness",
    "solids",
    "chloramines",
    "sulfate",
    "conductivity",
    "organic_carbon",
    "trihalomethanes",
    "turbidity",
]
TARGET = "category"


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python generate_data.py` first."
        )

    data = pd.read_csv(DATA_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")
    if data[required_columns].isnull().any().any():
        raise ValueError("Dataset contains empty values. Check the generated CSV.")
    if data[TARGET].nunique() < 2:
        raise ValueError("The dataset must contain at least two categories.")

    input_values = data[FEATURES]
    target_values = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        input_values,
        target_values,
        test_size=0.2,
        random_state=42,
        stratify=target_values,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Test accuracy on synthetic data: {accuracy:.2%}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
