"""
feature_creation.py  (Stage 3 of the pipeline)

Tokenizes the train / validation / test CSV files (produced by
data_cleaning_split.py) for fine-tuning a T5 model on the
FINDINGS -> IMPRESSION summarization task.

T5 models expect a task prefix on the input text, so each findings string is
prefixed with "summarize: " before tokenization, per standard T5 usage.

Max lengths were chosen based on the word-count distribution of the dataset
(FINDINGS: ~30 words mean, 95th percentile ~59 words; IMPRESSION: ~8 words
mean, 95th percentile ~25 words), with headroom added for subword tokenization.

Usage:
    python -m src.feature_creation
    python -m src.feature_creation --model_name t5-small
"""

import argparse

from datasets import load_dataset
from transformers import T5Tokenizer

from src import config


def build_preprocess_fn(tokenizer):
    def preprocess(batch):
        inputs = [config.TASK_PREFIX + text for text in batch["findings"]]
        model_inputs = tokenizer(
            inputs, max_length=config.MAX_INPUT_LENGTH, truncation=True, padding="max_length"
        )
        labels = tokenizer(
            text_target=batch["impression"],
            max_length=config.MAX_TARGET_LENGTH,
            truncation=True,
            padding="max_length",
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return preprocess


def main(
    train_csv=config.TRAIN_CSV,
    validation_csv=config.VALIDATION_CSV,
    test_csv=config.TEST_CSV,
    output_dir=config.TOKENIZED_DIR,
    model_name=config.DEFAULT_MODEL_NAME,
):
    tokenizer = T5Tokenizer.from_pretrained(model_name)

    raw = load_dataset(
        "csv",
        data_files={"train": train_csv, "validation": validation_csv, "test": test_csv},
    )

    preprocess = build_preprocess_fn(tokenizer)
    tokenized = raw.map(
        preprocess,
        batched=True,
        remove_columns=["id", "findings", "impression"],
    )

    tokenized.save_to_disk(output_dir)
    tokenizer.save_pretrained(f"{output_dir}/tokenizer")

    print(f"Tokenized train examples:      {len(tokenized['train'])}")
    print(f"Tokenized validation examples: {len(tokenized['validation'])}")
    print(f"Tokenized test examples:       {len(tokenized['test'])}")
    print(f"Saved tokenized datasets + tokenizer to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tokenize report data for T5 fine-tuning.")
    parser.add_argument("--train_csv", default=config.TRAIN_CSV)
    parser.add_argument("--validation_csv", default=config.VALIDATION_CSV)
    parser.add_argument("--test_csv", default=config.TEST_CSV)
    parser.add_argument("--output_dir", default=config.TOKENIZED_DIR)
    parser.add_argument("--model_name", default=config.DEFAULT_MODEL_NAME)
    args = parser.parse_args()

    main(args.train_csv, args.validation_csv, args.test_csv, args.output_dir, args.model_name)
