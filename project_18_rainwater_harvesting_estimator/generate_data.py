"""Generate synthetic teaching data for the rainwater estimator."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "rainwater_training_data.csv"
NUMBER_OF_SAMPLES = 2500


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(
            [
                "roof_area_m2",
                "rainfall_mm",
                "effective_collection_factor",
                "harvestable_liters",
            ]
        )

        for _ in range(NUMBER_OF_SAMPLES):
            roof_area_m2 = round(rng.uniform(25, 500), 2)
            rainfall_mm = round(rng.uniform(0, 500), 2)
            effective_collection_factor = round(rng.uniform(0.55, 0.95), 3)

            # One millimetre of rain on one square metre equals one litre.
            harvestable_liters = (
                roof_area_m2
                * rainfall_mm
                * effective_collection_factor
            )
            writer.writerow(
                [
                    roof_area_m2,
                    rainfall_mm,
                    effective_collection_factor,
                    round(harvestable_liters, 2),
                ]
            )

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print(
        "Targets use a simplified formula; they are not measurements of "
        "real rainwater systems."
    )


if __name__ == "__main__":
    main()
