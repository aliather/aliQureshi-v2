"""
04_model_training.py

Fine-tunes a T5 model (default: t5-small) on the tokenized FINDINGS -> IMPRESSION
summarization task, using the tokenized dataset produced by
03_feature_creation.py.

Uses Hugging Face's Seq2SeqTrainer, which handles the training loop, batching,
checkpointing and logging. Training hyperparameters are exposed as CLI args
so they can be tuned/searched without editing the script (satisfies the
project's optional "hyperparameter optimization" step).

The final fine-tuned model + tokenizer are saved locally to --output_dir,
ready to be loaded by the evaluation script (05) and the API deployment
script (06).

Usage:
    python 04_model_training.py --tokenized_dir tokenized_data \
        --model_name t5-small --output_dir model \
        --epochs 4 --batch_size 8 --learning_rate 3e-4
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


def main(tokenized_dir, model_name, output_dir, epochs, batch_size, learning_rate, seed):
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

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    trainer.train()

    final_model_dir = f"{output_dir}/final"
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)

    print(f"Training complete. Final fine-tuned model saved to: {final_model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune T5 on radiology findings -> impression data.")
    parser.add_argument("--tokenized_dir", default="tokenized_data")
    parser.add_argument("--model_name", default="t5-small")
    parser.add_argument("--output_dir", default="model")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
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
