"""Generate a small synthetic reading-time dataset for the SDG 4 project."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "reading_data.csv"
NUMBER_OF_SAMPLES = 400


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(
            ["effective_pages", "reading_minutes"]
        )
        for _ in range(NUMBER_OF_SAMPLES):
            page_count = rng.randint(1, 150)
            familiarity_factor = rng.choice([0.85, 1.0, 1.2])
            effective_pages = page_count * familiarity_factor
            reading_minutes = max(
                1,
                round(effective_pages * 1.8 + rng.gauss(0, 3), 1),
            )
            writer.writerow([round(effective_pages, 2), reading_minutes])

    print(f"Generated {NUMBER_OF_SAMPLES} examples at {OUTPUT_PATH}")
    print("The data is synthetic and for classroom demonstration only.")


if __name__ == "__main__":
    main()
