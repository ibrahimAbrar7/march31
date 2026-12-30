"""Generate synthetic teaching examples for a simple noise classifier."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "synthetic_noise_training_data.csv"
NUMBER_OF_SAMPLES = 1000


def label_example_level(sound_level_db):
    """Apply project-defined example ranges; these are not safety limits."""
    if sound_level_db < 50:
        return "Lower synthetic category"
    if sound_level_db < 70:
        return "Middle synthetic category"
    return "Higher synthetic category"


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(["sound_level_db", "noise_category"])
        for _ in range(NUMBER_OF_SAMPLES):
            sound_level_db = round(rng.uniform(30, 100), 1)
            writer.writerow(
                [
                    sound_level_db,
                    label_example_level(sound_level_db),
                ]
            )

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("Categories use project-defined teaching ranges, not official guidance.")


if __name__ == "__main__":
    main()
