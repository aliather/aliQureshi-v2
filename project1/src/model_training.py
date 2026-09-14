"""
model_training.py  (Stage 4 of the pipeline)

Fine-tunes a T5 model (default: t5-small) on the tokenized FINDINGS -> IMPRESSION
summarization task, using the tokenized dataset produced by feature_creation.py.

*** Fix for reviewer Issue 3 (Critical) ***
This script now selects checkpoints using the VALIDATION split, not the test
split. The test set is never passed to the Trainer at all -- it is loaded
for the first and only time in model_evaluation.py, after training has
finished. This is what "test dataset remains completely unseen until final
evaluation" requires.

Uses Hugging Face's Seq2SeqTrainer, which handles the training loop, batching,
checkpointing and logging. Training hyperparameters are exposed as CLI args
so they can be tuned/searched without editing the script (satisfies the
project's optional "hyperparameter optimization" step).

The final fine-tuned model + tokenizer are saved to models/final/, ready to
be loaded by model_evaluation.py and the API.

Usage:
    python -m src.model_training
    python -m src.model_training --model_name t5-small --epochs 4 --batch_size 8 --learning_rate 3e-4
"""

import argparse

from datasets import load_from_disk
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    T5ForConditionalGeneration,
    T5Tokenizer,
)

from src import config


def main(
    tokenized_dir=config.TOKENIZED_DIR,
    model_name=config.DEFAULT_MODEL_NAME,
    output_dir=config.MODEL_DIR,
    epochs=config.DEFAULT_EPOCHS,
    batch_size=config.DEFAULT_BATCH_SIZE,
    learning_rate=config.DEFAULT_LEARNING_RATE,
    seed=config.DEFAULT_SEED,
):
    tokenized = load_from_disk(tokenized_dir)
    tokenizer = T5Tokenizer.from_pretrained(f"{tokenized_dir}/tokenizer")

    model = T5ForConditionalGeneration.from_pretrained(model_name)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=f"{output_dir}/checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        predict_with_generate=True,
        logging_steps=50,
        seed=seed,
        report_to="none",
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],  # validation, NOT test -- see module docstring
        data_collator=data_collator,
    )

    # `transformers` renamed the Seq2SeqTrainer tokenizer kwarg from
    # `tokenizer=` to `processing_class=` in newer releases. Try the new
    # name first and fall back, so this script works across versions
    # without needing to pin an exact transformers release.
    try:
        trainer = Seq2SeqTrainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = Seq2SeqTrainer(**trainer_kwargs, tokenizer=tokenizer)

    trainer.train()

    final_model_dir = config.FINAL_MODEL_DIR
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    print(f"Training complete. Final fine-tuned model saved to: {final_model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune T5 on radiology findings -> impression data.")
    parser.add_argument("--tokenized_dir", default=config.TOKENIZED_DIR)
    parser.add_argument("--model_name", default=config.DEFAULT_MODEL_NAME)
    parser.add_argument("--output_dir", default=config.MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning_rate", type=float, default=config.DEFAULT_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    main(
        args.tokenized_dir,
        args.model_name,
        args.output_dir,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )
