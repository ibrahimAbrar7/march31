"""Generate synthetic teaching data for the household water-use predictor."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "water_usage_training_data.csv"
NUMBER_OF_SAMPLES = 3000


def estimate_daily_liters(
    household_members,
    showers_per_person_per_day,
    average_shower_minutes,
    shower_flow_liters_per_minute,
    laundry_loads_per_week,
    garden_watering_minutes_per_day,
    garden_flow_liters_per_minute,
    other_use_liters_per_person_per_day,
):
    shower_liters = (
        household_members
        * showers_per_person_per_day
        * average_shower_minutes
        * shower_flow_liters_per_minute
    )
    laundry_liters = laundry_loads_per_week * 65 / 7
    garden_liters = (
        garden_watering_minutes_per_day * garden_flow_liters_per_minute
    )
    other_liters = (
        household_members * other_use_liters_per_person_per_day
    )
    return shower_liters + laundry_liters + garden_liters + other_liters


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(
            [
                "household_members",
                "showers_per_person_per_day",
                "average_shower_minutes",
                "shower_flow_liters_per_minute",
                "laundry_loads_per_week",
                "garden_watering_minutes_per_day",
                "garden_flow_liters_per_minute",
                "other_use_liters_per_person_per_day",
                "daily_water_liters",
            ]
        )

        for _ in range(NUMBER_OF_SAMPLES):
            household_members = rng.randint(1, 10)
            showers_per_person_per_day = round(rng.uniform(0, 2), 2)
            average_shower_minutes = round(rng.uniform(3, 20), 1)
            shower_flow_liters_per_minute = round(rng.uniform(5, 15), 1)
            laundry_loads_per_week = rng.randint(0, 14)
            garden_watering_minutes_per_day = round(rng.uniform(0, 120), 1)
            garden_flow_liters_per_minute = round(rng.uniform(3, 12), 1)
            other_use_liters_per_person_per_day = round(
                rng.uniform(15, 100), 1
            )

            formula_liters = estimate_daily_liters(
                household_members,
                showers_per_person_per_day,
                average_shower_minutes,
                shower_flow_liters_per_minute,
                laundry_loads_per_week,
                garden_watering_minutes_per_day,
                garden_flow_liters_per_minute,
                other_use_liters_per_person_per_day,
            )
            daily_water_liters = max(
                0.0,
                formula_liters * rng.uniform(0.95, 1.05)
                + rng.uniform(-5, 5),
            )
            writer.writerow(
                [
                    household_members,
                    showers_per_person_per_day,
                    average_shower_minutes,
                    shower_flow_liters_per_minute,
                    laundry_loads_per_week,
                    garden_watering_minutes_per_day,
                    garden_flow_liters_per_minute,
                    other_use_liters_per_person_per_day,
                    round(daily_water_liters, 2),
                ]
            )

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print(
        "Targets use an illustrative household-use formula with added "
        "variation; they are not measured water consumption."
    )


if __name__ == "__main__":
    main()
