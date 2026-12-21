"""
generate_data.py
------------------
Generates a synthetic, realistic student-performance dataset for the
"Student Exam Score Predictor" CBSE Class 12 AI project (Regression).

Features: hours_studied, attendance_percent, previous_score, sleep_hours
Target:   exam_score (0-100)

The relationship between features and score is defined with sensible
real-world logic (more study hours + attendance + sleep => higher score)
plus random noise, so the trained model has genuine, learnable patterns
to demonstrate during the viva.

Run:
    python generate_data.py
"""

import csv
import random
import os

random.seed(42)

OUTPUT_PATH = "data/student_data.csv"
NUM_STUDENTS = 300


def generate_row():
    hours_studied = round(random.uniform(0, 10), 1)
    attendance_percent = round(random.uniform(50, 100), 1)
    previous_score = round(random.uniform(30, 95), 1)
    sleep_hours = round(random.uniform(4, 9), 1)

    # Realistic weighted formula + noise
    base_score = (
        hours_studied * 4.5
        + attendance_percent * 0.25
        + previous_score * 0.30
        + sleep_hours * 1.5
    )
    noise = random.gauss(0, 5)
    exam_score = base_score + noise

    exam_score = max(0, min(100, round(exam_score, 1)))

    return [hours_studied, attendance_percent, previous_score, sleep_hours, exam_score]


def main():
    header = ["hours_studied", "attendance_percent", "previous_score", "sleep_hours", "exam_score"]
    rows = [generate_row() for _ in range(NUM_STUDENTS)]
    os.makedirs("data", exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Generated {NUM_STUDENTS} student records -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
