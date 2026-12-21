"""Generate a small synthetic dataset for the water-quality class demo."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "water_quality_data.csv"
NUMBER_OF_SAMPLES = 600
RANDOM_SEED = 42


def generate_dataset():
    """Create made-up teaching examples, not measured water samples."""
    random_generator = np.random.default_rng(RANDOM_SEED)

    data = pd.DataFrame(
        {
            "ph": random_generator.uniform(4.5, 9.5, NUMBER_OF_SAMPLES),
            "hardness": random_generator.uniform(50, 300, NUMBER_OF_SAMPLES),
            "solids": random_generator.uniform(500, 30000, NUMBER_OF_SAMPLES),
            "chloramines": random_generator.uniform(0.1, 10, NUMBER_OF_SAMPLES),
            "sulfate": random_generator.uniform(100, 500, NUMBER_OF_SAMPLES),
            "conductivity": random_generator.uniform(100, 2000, NUMBER_OF_SAMPLES),
            "organic_carbon": random_generator.uniform(1, 30, NUMBER_OF_SAMPLES),
            "trihalomethanes": random_generator.uniform(0, 150, NUMBER_OF_SAMPLES),
            "turbidity": random_generator.uniform(0, 10, NUMBER_OF_SAMPLES),
        }
    )

    # This made-up score is only a way to create learnable example labels.
    # It does not represent a health guideline or water-quality standard.
    synthetic_score = (
        data["solids"] / 30000
        + data["organic_carbon"] / 30
        + data["trihalomethanes"] / 150
        + data["turbidity"] / 10
        + random_generator.normal(0, 0.3, NUMBER_OF_SAMPLES)
    )
    data["category"] = np.where(
        synthetic_score >= 2.0,
        "Higher synthetic indicator",
        "Lower synthetic indicator",
    )

    measurement_columns = data.columns[:-1]
    data[measurement_columns] = data[measurement_columns].round(2)
    return data


def main():
    data = generate_dataset()
    data.to_csv(OUTPUT_PATH, index=False)
    print(
        f"Generated {len(data)} synthetic educational examples "
        f"and saved them to {OUTPUT_PATH}"
    )
    print("Category counts:")
    print(data["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
