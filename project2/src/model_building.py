"""
model_building.py

Stage 4: build the recommendation model's "memory" of the retailer's catalog.

    (1) Load the pre-trained CLIP ViT-B/32 image encoder (embedding_model.py).
    (2) Apply it to every cleaned catalog image, through the stage 3
        transformation chain, to get one 512-d unit-length embedding each.
    (3) Save the embeddings, plus everything the web app needs, to
        models/final/:
            embeddings.npy     float32 (N, 512), row i <-> catalog.csv row i
            catalog.csv        image ids, file names, original raw paths
            thumbnails/        small JPEGs the web app displays as results
            model_info.json    model name, embedding size, image count

models/final/ is self-contained: upload it as a folder (e.g. to the Hugging
Face Hub) and point the deployed app's ASSETS_DIR at it.
"""

import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src import config
from src.embedding_model import embed_tensors, load_encoder
from src.feature_creation import CatalogImageDataset, build_transform
from src.image_utils import resize_max_side


def write_thumbnails(catalog, source_dir, thumbnails_dir):
    if os.path.isdir(thumbnails_dir):
        shutil.rmtree(thumbnails_dir)
    os.makedirs(thumbnails_dir)
    for filename in catalog["clean_filename"]:
        with Image.open(os.path.join(source_dir, filename)) as img:
            thumb = resize_max_side(img.convert("RGB"), config.THUMBNAIL_MAX_SIDE)
        thumb.save(os.path.join(thumbnails_dir, filename), "JPEG", quality=85)


def main(
    model_name=config.DEFAULT_MODEL_NAME,
    batch_size=config.DEFAULT_BATCH_SIZE,
    num_workers=0,
    catalog_csv=config.CLEAN_CATALOG_CSV,
    images_dir=config.CLEAN_IMAGES_DIR,
    output_dir=config.FINAL_ASSETS_DIR,
):
    torch.set_num_threads(max(1, os.cpu_count() or 1))  # batch job: use every core

    catalog = pd.read_csv(catalog_csv)
    model, device = load_encoder(model_name)
    print(f"Loaded {model_name} on {device}")

    dataset = CatalogImageDataset(catalog, images_dir, build_transform())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    embeddings = np.zeros((len(dataset), model.config.projection_dim), dtype=np.float32)
    for batch_num, (pixel_values, indices) in enumerate(loader, start=1):
        embeddings[indices.numpy()] = embed_tensors(model, device, pixel_values).numpy()
        if batch_num % 20 == 0 or batch_num == len(loader):
            print(f"  embedded {min(batch_num * batch_size, len(dataset))}/{len(dataset)} images")

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, config.EMBEDDINGS_FILE), embeddings)
    catalog.to_csv(os.path.join(output_dir, config.CATALOG_FILE), index=False)
    write_thumbnails(catalog, images_dir, os.path.join(output_dir, config.THUMBNAILS_DIR))
    with open(os.path.join(output_dir, config.MODEL_INFO_FILE), "w") as f:
        json.dump(
            {
                "model_name": model_name,
                "embedding_dim": int(embeddings.shape[1]),
                "num_images": int(embeddings.shape[0]),
                "image_size": config.IMAGE_SIZE,
            },
            f,
            indent=2,
        )

    print(f"Saved {embeddings.shape[0]} embeddings of size {embeddings.shape[1]} to {output_dir}")
    return embeddings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed the cleaned catalog images with CLIP and save them.")
    parser.add_argument("--model_name", default=config.DEFAULT_MODEL_NAME)
    parser.add_argument("--batch_size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()
    main(args.model_name, args.batch_size, args.num_workers)
