"""
model_evaluation.py  (Stage 5 of the pipeline)

Evaluates the fine-tuned model (produced by model_training.py) on the
held-out TEST set, and demonstrates it on the 3 sample findings from the
project spec's "Appendix: Sample Findings for Prediction".

*** Fix for reviewer Issue 3 (Critical) ***
This is now the ONLY script in the pipeline that reads test.csv. It is read
exactly once, after training has completely finished, so the reported score
reflects genuinely unseen data. (Checkpoint selection during training uses
the separate validation set -- see model_training.py.)

Two things are produced, per the project's "Model Outputs" requirement:
    1. ROUGE1 F1 score on the full test set (must be >= 0.3).
    2. Fluent example predictions for the 3 fixed sample findings, so
       outputs can be visually checked against the given text inputs.

Usage:
    python -m src.model_evaluation
    python -m src.model_evaluation --model_dir models/final --test_csv data/processed/test.csv
"""

import argparse
import csv

from rouge_score import rouge_scorer

from src import config
from src.inference import generate_summary, load_model


def load_test_rows(test_csv):
    with open(test_csv, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate_rouge(model, tokenizer, device, test_rows):
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    f1_scores = []

    for i, row in enumerate(test_rows):
        prediction = generate_summary(model, tokenizer, device, row["findings"])
        score = scorer.score(row["impression"], prediction)["rouge1"].fmeasure
        f1_scores.append(score)

        if (i + 1) % 50 == 0:
            print(f"  scored {i + 1}/{len(test_rows)} test examples...")

    return sum(f1_scores) / len(f1_scores)


def main(model_dir=config.FINAL_MODEL_DIR, test_csv=config.TEST_CSV):
    model, tokenizer, device = load_model(model_dir)
    print(f"Using device: {device}")

    # --- 1. ROUGE1 F1 on the full, untouched test set ---
    test_rows = load_test_rows(test_csv)
    print(f"\nEvaluating on {len(test_rows)} held-out test examples (first time this data has been used)...")
    avg_rouge1_f1 = evaluate_rouge(model, tokenizer, device, test_rows)

    print(f"\n=== Test set ROUGE1 F1: {avg_rouge1_f1:.4f} (minimum required: 0.30) ===")
    if avg_rouge1_f1 < 0.3:
        print("WARNING: score is below the required minimum of 0.3.")

    # --- 2. Sample predictions from the appendix findings ---
    print("\n=== Sample predictions ===")
    for i, findings in enumerate(config.SAMPLE_FINDINGS, start=1):
        prediction = generate_summary(model, tokenizer, device, findings)
        print(f"\nSample {i}")
        print(f"Findings:   {findings}")
        print(f"Prediction: {prediction}")

    return avg_rouge1_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model with ROUGE1 F1 and sample predictions.")
    parser.add_argument("--model_dir", default=config.FINAL_MODEL_DIR)
    parser.add_argument("--test_csv", default=config.TEST_CSV)
    args = parser.parse_args()

    main(args.model_dir, args.test_csv)
