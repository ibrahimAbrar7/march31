"""Generate a small synthetic seedling-growth dataset for SDG 2."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "seedling_data.csv"
NUMBER_OF_SAMPLES = 400


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(["growth_index", "height_cm"])
        for _ in range(NUMBER_OF_SAMPLES):
            age_days = rng.randint(1, 30)
            sunlight_hours = rng.uniform(0, 12)
            watering_days = rng.randint(1, 7)
            growth_index = (
                age_days
                * (0.7 + sunlight_hours / 20)
                * (0.75 + watering_days / 20)
            )
            height_cm = max(0.1, growth_index * 0.28 + rng.gauss(0, 0.25))
            writer.writerow([round(growth_index, 2), round(height_cm, 2)])

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("The examples are illustrative, not measurements of real plants.")


if __name__ == "__main__":
    main()
