"""
02_data_cleaning_split.py

Cleans the flat reports CSV (produced by 01_data_processing.py) and creates
a reproducible train/test split for modelling.

Cleaning steps:
    - Collapse repeated whitespace in findings/impression text.
    - Drop exact duplicate (findings, impression) pairs. This is done BEFORE
      the split to prevent the same pair appearing in both train and test,
      which would leak test examples into training and inflate the
      evaluation score.

Note on the 'XXXX' tokens: these are the dataset's built-in de-identification
placeholders (masking ages, dates, sides, etc. in the original reports).
They are left in place rather than stripped, since removing them would
break sentence grammar; the model is expected to learn to reproduce them
in context, consistent with how they appear in real report text.

Usage:
    python 02_data_cleaning_split.py --input_csv reports_flat.csv \
        --train_csv train.csv --test_csv test.csv --test_size 0.1 --seed 42
"""

import argparse
import csv
import random
import re


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def load_and_clean(input_csv):
    rows = []
    with open(input_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["findings"] = normalize_whitespace(row["findings"])
            row["impression"] = normalize_whitespace(row["impression"])
            rows.append(row)

    n_before = len(rows)

    seen = set()
    deduped = []
    for row in rows:
        key = (row["findings"], row["impression"])
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    n_after = len(deduped)
    print(f"Rows before dedup: {n_before}")
    print(f"Rows after dedup: {n_after} (removed {n_before - n_after} exact duplicate pairs)")

    return deduped


def split_and_save(rows, train_csv, test_csv, test_size, seed):
    random.seed(seed)
    shuffled = rows[:]
    random.shuffle(shuffled)

    n_test = int(len(shuffled) * test_size)
    test_rows = shuffled[:n_test]
    train_rows = shuffled[n_test:]

    fieldnames = ["id", "findings", "impression"]
    for path, split_rows in [(train_csv, train_rows), (test_csv, test_rows)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(split_rows)

    print(f"Train rows: {len(train_rows)} -> {train_csv}")
    print(f"Test rows: {len(test_rows)} -> {test_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean report data and create train/test split.")
    parser.add_argument("--input_csv", default="reports_flat.csv")
    parser.add_argument("--train_csv", default="train.csv")
    parser.add_argument("--test_csv", default="test.csv")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cleaned_rows = load_and_clean(args.input_csv)
    split_and_save(cleaned_rows, args.train_csv, args.test_csv, args.test_size, args.seed)
