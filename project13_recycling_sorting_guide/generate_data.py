"""Generate synthetic teaching data for the recycling sorting guide."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "sorting_data.csv"
NUMBER_OF_SAMPLES = 500
MATERIALS = [
    "food scraps",
    "yard waste",
    "paper",
    "cardboard",
    "glass",
    "metal",
    "plastic",
    "foam",
    "fabric",
    "mixed material",
]
RECYCLABLE_MATERIALS = {"paper", "cardboard", "glass", "metal", "plastic"}


def suggest_bin(material, has_food_residue):
    if material in {"food scraps", "yard waste"}:
        return "Compost"
    if material in RECYCLABLE_MATERIALS and not has_food_residue:
        return "Recycling"
    return "Landfill"


def main():
    rng = random.Random(42)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as data_file:
        writer = csv.writer(data_file)
        writer.writerow(["material", "has_food_residue", "suggested_bin"])
        for _ in range(NUMBER_OF_SAMPLES):
            material = rng.choice(MATERIALS)
            has_food_residue = rng.choice([False, True])
            writer.writerow(
                [material, has_food_residue, suggest_bin(material, has_food_residue)]
            )

    print(f"Generated {NUMBER_OF_SAMPLES} synthetic examples at {OUTPUT_PATH}")
    print("These examples are for classroom demonstration, not local disposal rules.")


if __name__ == "__main__":
    main()
