"""Generate a small synthetic dataset for the air-quality class demo."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "air_quality_data.csv"
NUMBER_OF_SAMPLES = 600
RANDOM_SEED = 42


def generate_dataset():
    """Create illustrative examples, not measurements from real locations."""
    random_generator = np.random.default_rng(RANDOM_SEED)

    data = pd.DataFrame(
        {
            "pm25": random_generator.uniform(0, 250, NUMBER_OF_SAMPLES),
            "pm10": random_generator.uniform(0, 350, NUMBER_OF_SAMPLES),
            "no2": random_generator.uniform(0, 120, NUMBER_OF_SAMPLES),
            "so2": random_generator.uniform(0, 80, NUMBER_OF_SAMPLES),
            "co": random_generator.uniform(0, 10, NUMBER_OF_SAMPLES),
            "o3": random_generator.uniform(0, 180, NUMBER_OF_SAMPLES),
        }
    )

    # This score only creates example labels for learning classification.
    # It is not an official AQI calculation or a health standard.
    synthetic_score = (
        0.30 * data["pm25"] / 250
        + 0.20 * data["pm10"] / 350
        + 0.18 * data["no2"] / 120
        + 0.12 * data["so2"] / 80
        + 0.12 * data["co"] / 10
        + 0.08 * data["o3"] / 180
        + random_generator.normal(0, 0.08, NUMBER_OF_SAMPLES)
    )

    lower_limit, upper_limit = synthetic_score.quantile([1 / 3, 2 / 3])
    data["category"] = np.select(
        [
            synthetic_score <= lower_limit,
            synthetic_score <= upper_limit,
        ],
        [
            "Lower synthetic indicator",
            "Middle synthetic indicator",
        ],
        default="Higher synthetic indicator",
    )

    measurement_columns = [
        "pm25",
        "pm10",
        "no2",
        "so2",
        "co",
        "o3",
    ]
    data[measurement_columns] = data[measurement_columns].round(2)
    return data


def main():
    data = generate_dataset()
    data.to_csv(OUTPUT_PATH, index=False)
    print(
        f"Generated {len(data)} synthetic educational examples "
        f"and saved them to {OUTPUT_PATH}"
    )
    print("Synthetic category counts:")
    print(data["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
