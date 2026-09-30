"""
run_pipeline.py

Single entry point that reproduces the complete project from the supplied
raw images through to the saved model assets and the documented results:

    1. data_processing   -- inventory raw images into a manifest CSV
    2. data_cleaning     -- remove invalid + duplicate images, write cleaned copies
    3. feature_creation  -- visual check of the image transformation chain
    4. model_building    -- embed every cleaned image with CLIP and save the
                            embeddings, catalog and thumbnails to models/final/
    5. model_outputs     -- top-5 sample figure for one test image, plus
                            cosine-similarity statistics over all test images

Before running this, make sure:
    - You've installed dependencies:  pip install -r requirements.train.txt
    - The Kaggle 'images' folder is at:       data/raw/images/
    - test_images.zip is extracted into:      data/raw/test_images/

Usage:
    python run_pipeline.py
    python run_pipeline.py --batch_size 64 --test_image data/raw/test_images/dress.jpg
"""

import argparse

from src import config
from src.data_cleaning import main as clean_images
from src.data_processing import main as process_raw_data
from src.feature_creation import main as check_features
from src.model_building import main as build_model
from src.model_outputs import main as create_outputs


def main(
    model_name=config.DEFAULT_MODEL_NAME,
    batch_size=config.DEFAULT_BATCH_SIZE,
    num_workers=0,
    test_image=None,
    top_n=config.DEFAULT_TOP_N,
):
    print("\n[1/5] Inventorying raw images...")
    process_raw_data()

    print("\n[2/5] Removing invalid and duplicate images...")
    clean_images()

    print("\n[3/5] Checking the image transformation chain...")
    check_features()

    print("\n[4/5] Embedding the catalog with the image model...")
    build_model(model_name=model_name, batch_size=batch_size, num_workers=num_workers)

    print("\n[5/5] Creating sample recommendations and test-set statistics...")
    create_outputs(test_image=test_image, top_n=top_n)

    print("\nPipeline complete. Model assets saved to:", config.FINAL_ASSETS_DIR)
    print("Run the web app with: python app_local.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full raw images -> embeddings -> outputs pipeline end to end.")
    parser.add_argument("--model_name", default=config.DEFAULT_MODEL_NAME)
    parser.add_argument("--batch_size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--test_image", default=None)
    parser.add_argument("--top_n", type=int, default=config.DEFAULT_TOP_N)
    args = parser.parse_args()

    main(args.model_name, args.batch_size, args.num_workers, args.test_image, args.top_n)
