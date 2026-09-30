"""
image_utils.py

Small shared image helpers used by data cleaning, feature creation, and the
API, so every stage (and the live app) prepares images the same way.
"""

import numpy as np
from PIL import Image, ImageOps

from src import config


def to_rgb(img, background=config.PAD_COLOR):
    """Convert any PIL image to RGB, flattening transparency onto a light background."""
    img = ImageOps.exif_transpose(img)  # respect phone-camera rotation tags
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, background)
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return img.convert("RGB")


def resize_max_side(img, max_side):
    """Downscale (never upscale) so the longer side is at most max_side, keeping aspect ratio."""
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def pad_to_square(img, fill=config.PAD_COLOR):
    """Pad an image to a square canvas, centred, so a later centre-crop never cuts off garment edges."""
    width, height = img.size
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - width) // 2, (side - height) // 2))
    return canvas


def dhash(img, hash_size=8):
    """64-bit difference hash: compares neighbouring pixels of a tiny greyscale copy.

    Robust to re-encoding, resizing, and small compression artefacts, so it
    catches near-duplicate copies of the same photo that an exact file hash misses.
    """
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def tiny_thumbnail(img, size=32):
    """size x size RGB array, used to confirm dhash near-duplicate candidates pixel by pixel.

    dhash only sees greyscale shape, so two different garments with a similar
    silhouette (or the same garment in another colour) can share a hash. Comparing
    tiny colour thumbnails tells a genuine re-saved copy apart from those.
    """
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
