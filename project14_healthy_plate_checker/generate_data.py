"""Generate synthetic teaching data for the healthy plate checker."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "plate_data.csv"
NUMBER_OF_SAMPLES = 800
FEATURES = [
    "vegetables_percent",
    "fruit_percent",
    "whole_grains_percent",
    "protein_foods_percent",
    "other_foods_percent",
]


def check_plate(portions):
    fruit_and_vegetables = portions["vegetables_percent"] + portions["fruit_percent"]
    varied = (
        fruit_and_vegetables >= 30
        and 15 <= portions["whole_grains_percent"] <= 45
        and 10 <= portions["protein_foods_percent"] <= 35
        and portions["other_foods_percent"] <= 25
    )
    return "Variety across groups" if varied else "Explore more variety"


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.DictWriter(data_file, fieldnames=FEATURES + ["plate_check"])
        writer.writeheader()
        for _ in range(NUMBER_OF_SAMPLES):
            boundaries = [0] + sorted(rng.sample(range(1, 100), 4)) + [100]
            portions = {
                feature: boundaries[index + 1] - boundaries[index]
                for index, feature in enumerate(FEATURES)
            }
            writer.writerow({**portions, "plate_check": check_plate(portions)})

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("These examples illustrate food-group variety, not nutrition guidance.")


if __name__ == "__main__":
    main()
