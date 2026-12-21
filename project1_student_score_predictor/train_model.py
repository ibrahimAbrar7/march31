"""
train_model.py
----------------
Trains a Linear Regression model to predict a student's exam score from
study habits, and evaluates it using standard regression metrics
(as required in the CBSE AI Project Cycle "Evaluation" stage).

Run:
    python generate_data.py     # first, to create the dataset
    python train_model.py       # then, to train + evaluate + save the model
"""

import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/student_data.csv"
MODEL_PATH = "model.pkl"

FEATURES = ["hours_studied", "attendance_percent", "previous_score", "sleep_hours"]
TARGET = "exam_score"


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} records.")
    print("\nSample data:")
    print(df.head())

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\n--- Evaluation Metrics (Test Set) ---")
    print(f"Mean Absolute Error (MAE) : {mae:.2f}")
    print(f"Mean Squared Error  (MSE) : {mse:.2f}")
    print(f"Root Mean Squared Error   : {rmse:.2f}")
    print(f"R-squared (R2 Score)      : {r2:.3f}")

    print("\n--- Learned Coefficients ---")
    for feature, coef in zip(FEATURES, model.coef_):
        print(f"  {feature:20s}: {coef:+.3f}")
    print(f"  {'intercept':20s}: {model.intercept_:+.3f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
