"""
config.py

Central configuration for the pipeline: file paths, model defaults, and
image-processing constants shared across every script. Kept in one place so
paths are never hardcoded twice and never drift out of sync.
"""

import os

# --- Directories ---------------------------------------------------------
# ROOT_DIR = the project2/ folder itself, regardless of where scripts are run from.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
RAW_IMAGES_DIR = os.path.join(RAW_DIR, "images")            # the Kaggle 'images' folder
RAW_TEST_IMAGES_DIR = os.path.join(RAW_DIR, "test_images")  # extracted test_images.zip

PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
RAW_MANIFEST_CSV = os.path.join(PROCESSED_DIR, "raw_manifest.csv")
CLEAN_CATALOG_CSV = os.path.join(PROCESSED_DIR, "clean_catalog.csv")
REMOVED_IMAGES_CSV = os.path.join(PROCESSED_DIR, "removed_images.csv")
CLEAN_IMAGES_DIR = os.path.join(PROCESSED_DIR, "images")

# Everything the deployed app needs lives in models/final/, so it can be
# uploaded as one folder (e.g. to the Hugging Face Hub) and pointed at via
# the ASSETS_DIR environment variable.
MODEL_DIR = os.path.join(ROOT_DIR, "models")
FINAL_ASSETS_DIR = os.path.join(MODEL_DIR, "final")
EMBEDDINGS_FILE = "embeddings.npy"
CATALOG_FILE = "catalog.csv"
THUMBNAILS_DIR = "thumbnails"
# Single-file copy of thumbnails/ for hosting: tens of thousands of small files
# are slow to download one by one from the Hugging Face Hub.
THUMBNAILS_ARCHIVE = "thumbnails.zip"
MODEL_INFO_FILE = "model_info.json"

DOCS_DIR = os.path.join(ROOT_DIR, "docs")
SAMPLE_OUTPUT_FIGURE = os.path.join(DOCS_DIR, "sample_output.png")
EVALUATION_JSON = os.path.join(DOCS_DIR, "evaluation.json")

# --- Data cleaning constants ----------------------------------------------
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MIN_IMAGE_SIDE = 64             # images smaller than this (px) are treated as invalid
MAX_BLANK_STD = 3.0             # near-uniform images (pixel std below this) are treated as invalid
NEAR_DUPLICATE_MAX_DISTANCE = 4  # max Hamming distance (of 64 bits) between perceptual hashes

# Cleaned copies are stored at this max side length -- plenty for a
# 224px model input, and keeps the processed folder small.
CLEAN_MAX_SIDE = 512
THUMBNAIL_MAX_SIDE = 256
PAD_COLOR = (255, 255, 255)     # product photos are on light backgrounds

# --- Model constants --------------------------------------------------------
DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"
IMAGE_SIZE = 224
# CLIP's own normalisation statistics (from the original OpenAI release).
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

DEFAULT_BATCH_SIZE = 32
DEFAULT_TOP_N = 5
TARGET_SIMILARITY = 0.7          # spec: typical cosine similarity should be above this
DEFAULT_SEED = 42
