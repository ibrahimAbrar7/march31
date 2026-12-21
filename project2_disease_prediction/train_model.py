"""
Train a diabetes progression regression model for the CBSE Class 12 AI project.

The scikit-learn diabetes dataset is bundled with the package, so training
does not require downloading data.

Run:
    python train_model.py
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from model_utils import build_model


def main():
    dataset = load_diabetes(as_frame=True)
    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Dataset shape: {X.shape}")
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
    print("\n--- Evaluation Metrics (held-out test set) ---")
    print(f"R² score: {r2_score(y_test, predictions):.3f}")
    print(f"Mean absolute error: {mean_absolute_error(y_test, predictions):.2f}")
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"Root mean squared error: {rmse:.2f}")

    importances = pd.Series(model.feature_importances_, index=X.columns)
    print("\nTop 5 feature importances:")
    print(importances.sort_values(ascending=False).head(5))

    print("\nThe dashboard trains its model locally when it starts.")


if __name__ == "__main__":
    main()
