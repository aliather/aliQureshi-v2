"""
Tests for stages 1-2 (data processing + cleaning) on small synthetic images.
No model download needed. Run from the project2/ folder with:
    python -m pytest tests
"""

import os

import numpy as np
import pandas as pd
from PIL import Image

from src import data_cleaning, data_processing


def _noise_image(seed, size=(200, 260), tint=(0, 0, 0)):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 200, size=(size[1], size[0], 3)) + np.array(tint)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def test_removes_invalid_and_duplicate_images(tmp_path):
    raw = tmp_path / "raw"
    (raw / "sub").mkdir(parents=True)
    processed = tmp_path / "processed"

    original = _noise_image(1)
    original.save(raw / "a.jpg", quality=95)
    original.save(raw / "sub" / "a_copy.jpg", quality=95)           # same encoder settings: exact duplicate
    (raw / "a_exact.jpg").write_bytes((raw / "a.jpg").read_bytes())  # exact duplicate
    original.resize((150, 195)).save(raw / "a_resized.png")          # near duplicate
    _noise_image(2).save(raw / "b.jpg")                               # distinct
    _noise_image(1, tint=(55, 0, 0)).save(raw / "a_red.jpg")         # same shape, different colour: kept
    Image.new("RGB", (200, 200), (240, 240, 240)).save(raw / "blank.jpg")
    _noise_image(3, size=(20, 20)).save(raw / "tiny.jpg")
    (raw / "broken.jpg").write_bytes(b"not really a jpeg")
    (raw / "notes.txt").write_text("hello")

    manifest_csv = processed / "manifest.csv"
    data_processing.main(str(raw), str(manifest_csv))
    catalog, removed = data_cleaning.main(
        manifest_csv=str(manifest_csv),
        raw_images_dir=str(raw),
        clean_images_dir=str(processed / "images"),
        catalog_csv=str(processed / "catalog.csv"),
        removed_csv=str(processed / "removed.csv"),
    )

    reasons = dict(zip(removed["raw_path"], removed["reason"]))
    assert reasons["broken.jpg"] == "unreadable"
    assert reasons["notes.txt"] == "unreadable"
    assert reasons["tiny.jpg"] == "too_small"
    assert reasons["blank.jpg"] == "blank"
    assert reasons["a_exact.jpg"] == "exact_duplicate"
    assert reasons["a_resized.png"] == "near_duplicate"
    assert reasons[os.path.join("sub", "a_copy.jpg")] == "exact_duplicate"

    kept = set(catalog["raw_path"])
    assert {"a.jpg", "a_red.jpg", "b.jpg"} == kept
    # Cleaned files exist on disk for exactly the kept images, all RGB and within the size cap.
    files = sorted(os.listdir(processed / "images"))
    assert files == sorted(catalog["clean_filename"])
    for name in files:
        with Image.open(processed / "images" / name) as img:
            assert img.mode == "RGB" and max(img.size) <= 512
    assert pd.read_csv(processed / "catalog.csv")["image_id"].is_unique


def test_transparent_png_is_flattened_onto_white(tmp_path):
    from src.image_utils import to_rgb

    rgba = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    assert to_rgb(rgba).getpixel((0, 0)) == (255, 255, 255)
