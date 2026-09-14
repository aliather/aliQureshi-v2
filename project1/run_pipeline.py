"""
run_pipeline.py

Single entry point that reproduces the complete project from the supplied
raw data through to a trained, evaluated model:

    1. data_processing    -- parse raw XML reports into a flat CSV
    2. data_cleaning_split -- clean + create train/validation/test CSVs
    3. feature_creation   -- tokenize all three splits for T5
    4. model_training      -- fine-tune T5, selecting checkpoints on validation
    5. model_evaluation    -- report ROUGE-1 F1 on the untouched test set
                              + sample predictions

Before running this, make sure:
    - You've installed dependencies:  pip install -r requirements.train.txt
    - You've placed the extracted 'ecgen-radiology' folder (from
      NLMCXR_reports.tgz) in: data/raw/ecgen-radiology/

Usage:
    python run_pipeline.py
    python run_pipeline.py --epochs 6 --model_name t5-small
"""

import argparse

from src import config
from src.data_cleaning_split import main as clean_and_split
from src.data_processing import main as process_raw_data
from src.feature_creation import main as create_features
from src.model_evaluation import main as evaluate_model
from src.model_training import main as train_model


def main(
    model_name=config.DEFAULT_MODEL_NAME,
    epochs=config.DEFAULT_EPOCHS,
    batch_size=config.DEFAULT_BATCH_SIZE,
    learning_rate=config.DEFAULT_LEARNING_RATE,
    test_size=config.DEFAULT_TEST_SIZE,
    validation_size=config.DEFAULT_VALIDATION_SIZE,
    seed=config.DEFAULT_SEED,
):
    print("\n[1/5] Processing raw XML reports...")
    process_raw_data()

    print("\n[2/5] Cleaning data and creating train/validation/test split...")
    clean_and_split(test_size=test_size, validation_size=validation_size, seed=seed)

    print("\n[3/5] Tokenizing all splits...")
    create_features(model_name=model_name)

    print("\n[4/5] Fine-tuning model...")
    train_model(model_name=model_name, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed)

    print("\n[5/5] Evaluating on the held-out test set...")
    evaluate_model()

    print("\nPipeline complete. Final model saved to:", config.FINAL_MODEL_DIR)
    print("Run the API with: python app_local.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full data -> train -> evaluate pipeline end to end.")
    parser.add_argument("--model_name", default=config.DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning_rate", type=float, default=config.DEFAULT_LEARNING_RATE)
    parser.add_argument("--test_size", type=float, default=config.DEFAULT_TEST_SIZE)
    parser.add_argument("--validation_size", type=float, default=config.DEFAULT_VALIDATION_SIZE)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = parser.parse_args()

    main(
        args.model_name,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.test_size,
        args.validation_size,
        args.seed,
    )
