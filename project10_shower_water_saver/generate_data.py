"""Create a tiny synthetic dataset for the shower-water estimator."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "shower_data.csv"
NUMBER_OF_SAMPLES = 400


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(["effective_flow_liters", "shower_water_liters"])
        for _ in range(NUMBER_OF_SAMPLES):
            minutes = rng.uniform(1, 30)
            flow_rate = rng.uniform(4, 15)
            effective_flow = minutes * flow_rate
            water_used = max(0.0, effective_flow + rng.gauss(0, 0.6))
            writer.writerow([round(effective_flow, 2), round(water_used, 2)])

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("These examples are for learning, not measured household water use.")


if __name__ == "__main__":
    main()
