"""
config.py

Central configuration for the pipeline: file paths, model defaults, and
task-specific constants shared across every script. Kept in one place so
paths are never hardcoded twice and never drift out of sync.
"""

import os

# --- Directories ---------------------------------------------------------
# ROOT_DIR = the project1/ folder itself, regardless of where scripts are run from.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw", "ecgen-radiology")
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")

REPORTS_FLAT_CSV = os.path.join(PROCESSED_DIR, "reports_flat.csv")
TRAIN_CSV = os.path.join(PROCESSED_DIR, "train.csv")
VALIDATION_CSV = os.path.join(PROCESSED_DIR, "validation.csv")
TEST_CSV = os.path.join(PROCESSED_DIR, "test.csv")

TOKENIZED_DIR = os.path.join(PROCESSED_DIR, "tokenized_data")

MODEL_DIR = os.path.join(ROOT_DIR, "models")
FINAL_MODEL_DIR = os.path.join(MODEL_DIR, "final")
CHECKPOINTS_DIR = os.path.join(MODEL_DIR, "checkpoints")

# --- Task / model constants ----------------------------------------------
TASK_PREFIX = "summarize: "
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 48
DEFAULT_MODEL_NAME = "t5-small"

# --- Split / training defaults --------------------------------------------
DEFAULT_TEST_SIZE = 0.1          # fraction of ALL data held out as the final test set
DEFAULT_VALIDATION_SIZE = 0.1    # fraction of the REMAINING (non-test) data used for validation
DEFAULT_SEED = 42

DEFAULT_EPOCHS = 4
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 3e-4

# Fixed sample findings from the project spec's "Appendix: Sample Findings
# for Prediction" — used for qualitative sample predictions in evaluation.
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
