"""
data_processing.py

Stage 1: inventory the raw Kaggle 'images' folder into a flat manifest CSV.

For every file under data/raw/images/ (searched recursively, since the
download may contain sub-folders) it records the file's path, size, and
whether it can actually be decoded as an image, along with its dimensions,
colour mode, and an MD5 hash of the file bytes. Nothing is removed here:
stage 2 (data_cleaning.py) decides what to drop based on this manifest.
"""

import argparse
import hashlib
import os

import pandas as pd
from PIL import Image

from src import config


def inspect_image(path):
    """Return a dict describing one raw file, including whether it decodes."""
    record = {
        "extension": os.path.splitext(path)[1].lower(),
        "file_size": os.path.getsize(path),
        "width": None,
        "height": None,
        "mode": None,
        "readable": False,
        "error": "",
    }
    with open(path, "rb") as f:
        record["file_md5"] = hashlib.md5(f.read()).hexdigest()

    try:
        # verify() catches truncated/corrupt headers; a second open + load()
        # catches files whose pixel data is broken (verify() doesn't decode).
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            record["width"], record["height"] = img.size
            record["mode"] = img.mode
        record["readable"] = True
    except Exception as exc:  # PIL raises many different exception types
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def main(raw_images_dir=config.RAW_IMAGES_DIR, output_csv=config.RAW_MANIFEST_CSV):
    if not os.path.isdir(raw_images_dir):
        raise FileNotFoundError(
            f"Raw images folder not found: {raw_images_dir}\n"
            "Download the Vibrent dataset from Kaggle and place its 'images' folder there (see README)."
        )

    records = []
    for dirpath, _, filenames in os.walk(raw_images_dir):
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            path = os.path.join(dirpath, filename)
            record = {"raw_path": os.path.relpath(path, raw_images_dir), "filename": filename}
            record.update(inspect_image(path))
            records.append(record)

    if not records:
        raise FileNotFoundError(f"No files found in {raw_images_dir}")

    manifest = pd.DataFrame(records).sort_values("raw_path").reset_index(drop=True)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    manifest.to_csv(output_csv, index=False)

    print(f"Scanned {len(manifest)} files in {raw_images_dir}")
    print(f"  readable images: {int(manifest['readable'].sum())}")
    print(f"  unreadable files: {int((~manifest['readable']).sum())}")
    print(f"Manifest saved to {output_csv}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inventory the raw images into a manifest CSV.")
    parser.add_argument("--raw_images_dir", default=config.RAW_IMAGES_DIR)
    args = parser.parse_args()
    main(args.raw_images_dir)
