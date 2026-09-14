"""
data_cleaning_split.py  (Stage 2 of the pipeline)

Cleans the flat reports CSV (produced by data_processing.py) and creates a
reproducible THREE-WAY train / validation / test split.

*** Fix for reviewer Issue 3 (Critical) ***
Earlier versions of this project only split into train/test, and the "test"
split was then reused as the eval_dataset during training (for checkpoint
selection) AND as the final reported metric. That is data leakage: the same
held-out examples influenced which checkpoint got picked, so the final
ROUGE-1 score was not a fair measure of unseen-data performance.

This version creates three disjoint sets:
    - train.csv       -> used only for gradient updates
    - validation.csv  -> used only during training, for checkpoint/model
                          selection (early stopping, "best" checkpoint)
    - test.csv         -> touched ONLY ONCE, by 05/model_evaluation.py,
                          after training is completely finished

Splitting order: first carve off the test set from the full cleaned data,
then carve the validation set out of what's left. This guarantees test
examples are never seen by validation_size or train_size logic.

Cleaning steps (unchanged from the original):
    - Collapse repeated whitespace in findings/impression text.
    - Drop exact duplicate (findings, impression) pairs BEFORE splitting,
      so the same pair can never land in two different splits.

Note on the 'XXXX' tokens: these are the dataset's built-in de-identification
placeholders (masking ages, dates, sides, etc.). They are left in place
rather than stripped, since removing them would break sentence grammar.

Usage:
    python -m src.data_cleaning_split
    python -m src.data_cleaning_split --test_size 0.1 --validation_size 0.1 --seed 42
"""

import argparse
import csv
import os
import random
import re

from src import config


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


def three_way_split(rows, test_size, validation_size, seed):
    random.seed(seed)
    shuffled = rows[:]
    random.shuffle(shuffled)

    n_test = int(len(shuffled) * test_size)
    test_rows = shuffled[:n_test]
    remaining = shuffled[n_test:]

    n_val = int(len(remaining) * validation_size)
    val_rows = remaining[:n_val]
    train_rows = remaining[n_val:]

    return train_rows, val_rows, test_rows


def save_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = ["id", "findings", "impression"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(
    input_csv=config.REPORTS_FLAT_CSV,
    train_csv=config.TRAIN_CSV,
    validation_csv=config.VALIDATION_CSV,
    test_csv=config.TEST_CSV,
    test_size=config.DEFAULT_TEST_SIZE,
    validation_size=config.DEFAULT_VALIDATION_SIZE,
    seed=config.DEFAULT_SEED,
):
    cleaned_rows = load_and_clean(input_csv)
    train_rows, val_rows, test_rows = three_way_split(cleaned_rows, test_size, validation_size, seed)

    save_csv(train_csv, train_rows)
    save_csv(validation_csv, val_rows)
    save_csv(test_csv, test_rows)

    print(f"Train rows:      {len(train_rows)} -> {train_csv}")
    print(f"Validation rows: {len(val_rows)} -> {validation_csv}")
    print(f"Test rows:       {len(test_rows)} -> {test_csv}  (held out, untouched until final evaluation)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean report data and create a train/validation/test split.")
    parser.add_argument("--input_csv", default=config.REPORTS_FLAT_CSV)
    parser.add_argument("--train_csv", default=config.TRAIN_CSV)
    parser.add_argument("--validation_csv", default=config.VALIDATION_CSV)
    parser.add_argument("--test_csv", default=config.TEST_CSV)
    parser.add_argument("--test_size", type=float, default=config.DEFAULT_TEST_SIZE)
    parser.add_argument("--validation_size", type=float, default=config.DEFAULT_VALIDATION_SIZE)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    main(
        args.input_csv,
        args.train_csv,
        args.validation_csv,
        args.test_csv,
        args.test_size,
        args.validation_size,
        args.seed,
    )
