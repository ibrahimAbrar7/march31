"""Generate a small synthetic dataset for the SDG 3 rest-window demo."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "rest_data.csv"
NUMBER_OF_SAMPLES = 400


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(["hours_in_bed", "wakeups", "estimated_sleep_hours"])
        for _ in range(NUMBER_OF_SAMPLES):
            hours_in_bed = rng.uniform(4, 12)
            wakeups = rng.randint(0, 5)
            interruption_time = wakeups * rng.uniform(0.04, 0.18)
            estimated_sleep = max(
                0.0,
                min(
                    hours_in_bed,
                    hours_in_bed - interruption_time + rng.gauss(0, 0.12),
                ),
            )
            writer.writerow(
                [
                    round(hours_in_bed, 2),
                    wakeups,
                    round(estimated_sleep, 2),
                ]
            )

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("These examples are illustrative, not measured sleep data.")


if __name__ == "__main__":
    main()
