"""
inference.py

Single shared implementation of "load the fine-tuned model" and "generate an
impression from findings text". Both model_evaluation.py and api.py import
this instead of each having their own copy -- previously this logic was
duplicated between the evaluation script and the API script.
"""

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from src import config


def load_model(model_dir=config.FINAL_MODEL_DIR):
    """Load the fine-tuned model + tokenizer onto the best available device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = T5Tokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()
    return model, tokenizer, device


def generate_summary(model, tokenizer, device, findings_text):
    """Generate an IMPRESSION summary for a single FINDINGS string."""
    inputs = tokenizer(
        config.TASK_PREFIX + findings_text,
        max_length=config.MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=config.MAX_TARGET_LENGTH,
            num_beams=4,
            early_stopping=True,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
