"""Generate synthetic neighborhood data for a public transport service-gap demo."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "transport_gap_data.csv"
NUMBER_OF_SAMPLES = 700


def classify_gap(population_density, stops_per_km2, services_per_hour,
                 walk_minutes, accessibility_score):
    """Create a classroom priority label from realistic planning factors."""
    gap_score = (
        (population_density / 1000) * 1.8
        + walk_minutes * 1.35
        - stops_per_km2 * 3.5
        - services_per_hour * 2.2
        - accessibility_score * 4.0
    )
    if gap_score >= 12:
        return "High"
    if gap_score >= 4:
        return "Moderate"
    return "Low"


def main():
    rng = random.Random(15)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow([
            "population_density",
            "stops_per_km2",
            "services_per_hour",
            "walk_minutes",
            "accessibility_score",
            "service_gap",
        ])

        for _ in range(NUMBER_OF_SAMPLES):
            population_density = rng.randint(800, 18000)
            stops_per_km2 = rng.randint(1, 24)
            services_per_hour = rng.randint(2, 20)
            walk_minutes = rng.randint(3, 30)
            accessibility_score = rng.randint(1, 5)
            service_gap = classify_gap(
                population_density,
                stops_per_km2,
                services_per_hour,
                walk_minutes,
                accessibility_score,
            )
            writer.writerow([
                population_density,
                stops_per_km2,
                services_per_hour,
                walk_minutes,
                accessibility_score,
                service_gap,
            ])

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("These examples are for classroom use, not transport planning decisions.")


if __name__ == "__main__":
    main()
