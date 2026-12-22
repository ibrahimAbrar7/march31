"""Generate synthetic teaching data for the beach litter estimator."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "beach_litter_data.csv"
NUMBER_OF_SAMPLES = 800


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(
            [
                "daily_visitors",
                "public_bins",
                "cleanup_days_per_week",
                "estimated_litter_items_per_week",
            ]
        )
        for _ in range(NUMBER_OF_SAMPLES):
            daily_visitors = rng.randint(100, 3000)
            public_bins = rng.randint(0, 25)
            cleanup_days = rng.randint(0, 7)
            estimated_litter = max(
                0,
                60
                + daily_visitors * 0.04
                - public_bins * 1.2
                - cleanup_days * 3
                + rng.gauss(0, 8),
            )
            writer.writerow(
                [
                    daily_visitors,
                    public_bins,
                    cleanup_days,
                    round(estimated_litter, 1),
                ]
            )

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("These examples are for classroom use, not measured beach litter data.")


if __name__ == "__main__":
    main()
