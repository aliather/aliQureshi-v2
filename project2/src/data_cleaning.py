"""
data_cleaning.py

Stage 2: remove invalid and duplicate images, and write cleaned copies.

Removed as INVALID:
    - files that can't be decoded as images (from the stage 1 manifest)
    - files with a non-image extension
    - images smaller than MIN_IMAGE_SIDE on either side
    - blank / near-uniform images (pixel standard deviation below MAX_BLANK_STD)

Removed as DUPLICATES (the first copy, in sorted path order, is kept):
    - exact duplicates: identical file bytes (MD5)
    - near duplicates: the same photo re-saved/resized, detected with a 64-bit
      perceptual difference hash (Hamming distance <= NEAR_DUPLICATE_MAX_DISTANCE)
      AND near-identical pixels on a 32x32 colour thumbnail (at most 1% of
      pixels differing noticeably). The pixel check matters for a fashion
      catalog: a different garment with a similar silhouette, or the same
      garment in another colour, can share a shape hash but is a genuinely
      different product.

Every kept image is converted to RGB (transparency flattened onto white),
downscaled to at most CLEAN_MAX_SIDE, and saved as JPEG to
data/processed/images/. The cleaned catalog and a log of every removed file
(with the reason) are written as CSVs.
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from src import config
from src.image_utils import dhash, resize_max_side, tiny_thumbnail, to_rgb

PIXEL_DIFFERENCE_LEVEL = 32              # a thumbnail pixel "differs" if any channel differs by more than this (0-255)
NEAR_DUPLICATE_MAX_DIFFERING_PIXELS = 0.01  # ...and at most this share of pixels may differ


def _popcount(values):
    """Number of set bits per uint64 (vectorised), with a fallback for NumPy < 2.0."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    as_bytes = values.view(np.uint8).reshape(-1, 8)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[as_bytes].sum(axis=1)


def find_near_duplicates(hashes, thumbnails, max_distance, max_differing_pixels):
    """Return {index_of_duplicate: index_of_kept_original} for near-duplicate images.

    Greedy in index order: each image not already marked as a duplicate
    claims every later image whose hash is within max_distance bits AND whose
    thumbnail differs in at most max_differing_pixels of its pixels.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    thumbnails = np.asarray(thumbnails, dtype=np.int16)
    duplicate_of = {}
    for i in range(len(hashes)):
        if i in duplicate_of:
            continue
        later = np.arange(i + 1, len(hashes))
        candidates = later[_popcount(hashes[later] ^ hashes[i]) <= max_distance]
        if candidates.size == 0:
            continue
        differing = (np.abs(thumbnails[candidates] - thumbnails[i]).max(axis=-1) > PIXEL_DIFFERENCE_LEVEL).mean(axis=(1, 2))
        for j in candidates[differing <= max_differing_pixels]:
            duplicate_of.setdefault(int(j), i)
    return duplicate_of


def make_image_id(raw_path):
    """Stable, filesystem-safe id derived from the raw path (sub-folders joined with '__')."""
    stem = os.path.splitext(raw_path)[0]
    return stem.replace("\\", "/").replace("/", "__")


def main(
    manifest_csv=config.RAW_MANIFEST_CSV,
    raw_images_dir=config.RAW_IMAGES_DIR,
    clean_images_dir=config.CLEAN_IMAGES_DIR,
    catalog_csv=config.CLEAN_CATALOG_CSV,
    removed_csv=config.REMOVED_IMAGES_CSV,
):
    manifest = pd.read_csv(manifest_csv, keep_default_na=False)
    removed = []

    def drop(rows, reason, detail=""):
        for _, row in rows.iterrows():
            removed.append({"raw_path": row["raw_path"], "reason": reason, "detail": detail or row.get("error", "")})

    # 1. Invalid: undecodable, wrong extension, too small.
    readable = manifest["readable"].astype(str).str.lower() == "true"
    drop(manifest[~readable], "unreadable")
    manifest = manifest[readable]

    bad_extension = ~manifest["extension"].isin(config.VALID_EXTENSIONS)
    drop(manifest[bad_extension], "invalid_extension")
    manifest = manifest[~bad_extension]

    width = pd.to_numeric(manifest["width"])
    height = pd.to_numeric(manifest["height"])
    too_small = (width < config.MIN_IMAGE_SIDE) | (height < config.MIN_IMAGE_SIDE)
    drop(manifest[too_small], "too_small")
    manifest = manifest[~too_small]

    # 2. Exact duplicates: identical bytes.
    exact_dup = manifest.duplicated(subset="file_md5", keep="first")
    first_by_md5 = manifest.drop_duplicates("file_md5").set_index("file_md5")["raw_path"]
    for _, row in manifest[exact_dup].iterrows():
        removed.append({"raw_path": row["raw_path"], "reason": "exact_duplicate", "detail": first_by_md5[row["file_md5"]]})
    manifest = manifest[~exact_dup].reset_index(drop=True)

    # 3. Load each remaining image once: blank check, hashes, cleaned copy.
    # Cleaned copies are written straight to disk (holding tens of thousands
    # of decoded images in memory isn't feasible); near duplicates found in
    # step 4 are deleted again afterwards.
    if os.path.isdir(clean_images_dir):
        shutil.rmtree(clean_images_dir)  # generated folder: start fresh so stale files never linger
    os.makedirs(clean_images_dir)
    catalog, hashes, thumbnails, used_ids = [], [], [], set()
    for _, row in manifest.iterrows():
        with Image.open(os.path.join(raw_images_dir, row["raw_path"])) as img:
            rgb = to_rgb(img)
        if np.asarray(rgb.resize((64, 64)), dtype=np.float32).std() < config.MAX_BLANK_STD:
            removed.append({"raw_path": row["raw_path"], "reason": "blank", "detail": ""})
            continue
        clean = resize_max_side(rgb, config.CLEAN_MAX_SIDE)
        image_id = make_image_id(row["raw_path"])
        if image_id in used_ids:  # e.g. 'x.jpg' and 'x.png' in the same folder
            image_id = f"{image_id}_{row['extension'].lstrip('.')}"
        used_ids.add(image_id)
        clean_filename = f"{image_id}.jpg"
        clean.save(os.path.join(clean_images_dir, clean_filename), "JPEG", quality=95)
        catalog.append(
            {
                "image_id": image_id,
                "clean_filename": clean_filename,
                "raw_path": row["raw_path"],
                "width": clean.size[0],
                "height": clean.size[1],
            }
        )
        hashes.append(dhash(clean))
        thumbnails.append(tiny_thumbnail(clean))

    # 4. Near duplicates.
    duplicate_of = find_near_duplicates(
        hashes, thumbnails, config.NEAR_DUPLICATE_MAX_DISTANCE, NEAR_DUPLICATE_MAX_DIFFERING_PIXELS
    )
    for idx, original_idx in sorted(duplicate_of.items()):
        entry = catalog[idx]
        removed.append({"raw_path": entry["raw_path"], "reason": "near_duplicate", "detail": catalog[original_idx]["raw_path"]})
        os.remove(os.path.join(clean_images_dir, entry["clean_filename"]))
    catalog = [entry for idx, entry in enumerate(catalog) if idx not in duplicate_of]

    catalog = pd.DataFrame(catalog, columns=["image_id", "clean_filename", "raw_path", "width", "height"])
    removed = pd.DataFrame(removed, columns=["raw_path", "reason", "detail"])
    catalog.to_csv(catalog_csv, index=False)
    removed.to_csv(removed_csv, index=False)

    print(f"Kept {len(catalog)} clean images -> {clean_images_dir}")
    print(f"Removed {len(removed)} files:")
    for reason, count in removed["reason"].value_counts().items():
        print(f"  {reason}: {count}")
    print(f"Catalog saved to {catalog_csv}; removal log saved to {removed_csv}")
    return catalog, removed


if __name__ == "__main__":
    argparse.ArgumentParser(description="Remove invalid and duplicate images and write cleaned copies.").parse_args()
    main()
