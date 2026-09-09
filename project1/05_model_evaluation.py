"""
05_model_evaluation.py

Evaluates the fine-tuned model (produced by 04_model_training.py) on the
held-out test set, and demonstrates it on the 3 sample findings from the
project spec's "Appendix: Sample Findings for Prediction".

Two things are produced, per the project's "Model Outputs" requirement:
    1. ROUGE1 F1 score on the full test set (must be >= 0.3).
    2. Fluent example predictions for the 3 fixed sample findings, so
       outputs can be visually checked against the given text inputs.

Usage:
    python 05_model_evaluation.py --model_dir model/final --test_csv test.csv
"""

import argparse
import csv

import torch
from rouge_score import rouge_scorer
from transformers import T5ForConditionalGeneration, T5Tokenizer

TASK_PREFIX = "summarize: "
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 48

SAMPLE_FINDINGS = [
    "The trachea is midline. The cardiomediastinal silhouette is normal. The lungs are "
    "clear, without evidence of acute infiltrate or effusion. There is no pneumothorax. "
    "The visualized bony structures reveal no acute abnormalities.",
    "The lungs are clear. Heart size and mediastinal contours are normal. No osseous "
    "abnormalities.",
    "AP and lateral views were obtained. Bibasilar atelectasis and small left-sided "
    "pleural effusion. Stable cardiomegaly. No pneumothorax. Mild pulmonary vascular "
    "congestion.",
]


def load_test_rows(test_csv):
    with open(test_csv, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_summary(model, tokenizer, device, findings_text):
    inputs = tokenizer(
        TASK_PREFIX + findings_text,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    output_ids = model.generate(
        **inputs,
        max_length=MAX_TARGET_LENGTH,
        num_beams=4,
        early_stopping=True,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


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


def main(model_dir, test_csv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()

    # --- 1. ROUGE1 F1 on the full test set ---
    test_rows = load_test_rows(test_csv)
    print(f"\nEvaluating on {len(test_rows)} test examples...")
    with torch.no_grad():
        avg_rouge1_f1 = evaluate_rouge(model, tokenizer, device, test_rows)

    print(f"\n=== Test set ROUGE1 F1: {avg_rouge1_f1:.4f} (minimum required: 0.30) ===")
    if avg_rouge1_f1 < 0.3:
        print("WARNING: score is below the required minimum of 0.3.")

    # --- 2. Sample predictions from the appendix findings ---
    print("\n=== Sample predictions ===")
    with torch.no_grad():
        for i, findings in enumerate(SAMPLE_FINDINGS, start=1):
            prediction = generate_summary(model, tokenizer, device, findings)
            print(f"\nSample {i}")
            print(f"Findings:   {findings}")
            print(f"Prediction: {prediction}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model with ROUGE1 F1 and sample predictions.")
    parser.add_argument("--model_dir", default="model/final")
    parser.add_argument("--test_csv", default="test.csv")
    args = parser.parse_args()

    main(args.model_dir, args.test_csv)
