"""Generate synthetic teaching data for the SDG 12 food-waste project."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "data" / "weekly_food_waste.csv"
FEATURES = [
    "household_size",
    "meals_cooked_per_week",
    "meal_plan_days",
    "leftovers_reused_per_week",
    "fresh_items_bought_per_week",
    "storage_habit_score",
]
TARGET = "weekly_food_waste_kg"


def generate_dataset(number_of_samples=1600, random_seed=42):
    """Create reproducible examples; these are not measured household data."""
    rng = np.random.default_rng(random_seed)
    data = pd.DataFrame(
        {
            "household_size": rng.integers(1, 9, number_of_samples),
            "meals_cooked_per_week": rng.integers(3, 22, number_of_samples),
            "meal_plan_days": rng.integers(0, 8, number_of_samples),
            "leftovers_reused_per_week": rng.integers(0, 15, number_of_samples),
            "fresh_items_bought_per_week": rng.integers(0, 26, number_of_samples),
            "storage_habit_score": rng.integers(1, 6, number_of_samples),
        }
    )

    noise = rng.normal(0, 0.22, number_of_samples)
    data[TARGET] = (
        0.35
        + data["household_size"] * 0.20
        + data["meals_cooked_per_week"] * 0.055
        + data["fresh_items_bought_per_week"] * 0.075
        - data["meal_plan_days"] * 0.11
        - data["leftovers_reused_per_week"] * 0.085
        - data["storage_habit_score"] * 0.14
        + noise
    ).clip(lower=0.05)

    data[TARGET] = data[TARGET].round(2)
    return data


def main():
    dataset = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(dataset)} synthetic examples at {OUTPUT_PATH}")
    print("These examples are for classroom demonstration, not real measurements.")


if __name__ == "__main__":
    main()
