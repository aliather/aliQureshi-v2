"""
recommender.py

Stage 5: the output functions required by the spec, shared by the model
outputs script and the web API.

    (1) cosine_similarity(image_a, image_b)
            -> cosine similarity score between two input images
    (2) recommend(image, top_n)
            -> the top N most similar catalog images for any input image,
               ranked using the same cosine similarity as (1)

Both are methods of Recommender, which holds the loaded encoder, the
transformation chain, and the saved catalog embeddings, so they are loaded
once and reused for every query.
"""

import json
import os
import zipfile

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src import config
from src.embedding_model import embed_tensors, load_encoder
from src.feature_creation import build_transform


def resolve_assets_dir(assets_dir):
    """Return a local folder for the saved model assets.

    assets_dir may be a local path (e.g. models/final) or a Hugging Face Hub
    repo id such as "user/fashion-recommender-assets", which is downloaded
    once and cached -- this keeps large embeddings/thumbnails out of git.
    """
    if os.path.isdir(assets_dir):
        return assets_dir
    from huggingface_hub import list_repo_files, snapshot_download

    repo_type = os.environ.get("ASSETS_REPO_TYPE", "model")
    # When the repo has thumbnails.zip, skip any loose thumbnails/ files:
    # tens of thousands of small downloads are slow and rate-limited.
    ignore = None
    if config.THUMBNAILS_ARCHIVE in list_repo_files(assets_dir, repo_type=repo_type):
        ignore = [f"{config.THUMBNAILS_DIR}/*"]
    return snapshot_download(repo_id=assets_dir, repo_type=repo_type, ignore_patterns=ignore)


class Recommender:
    def __init__(self, assets_dir=config.FINAL_ASSETS_DIR):
        self.assets_dir = resolve_assets_dir(assets_dir)
        with open(os.path.join(self.assets_dir, config.MODEL_INFO_FILE)) as f:
            self.model_info = json.load(f)
        self.catalog = pd.read_csv(os.path.join(self.assets_dir, config.CATALOG_FILE))
        self.embeddings = torch.from_numpy(np.load(os.path.join(self.assets_dir, config.EMBEDDINGS_FILE)))
        if len(self.catalog) != len(self.embeddings):
            raise ValueError("catalog.csv and embeddings.npy are out of sync; re-run model_building.py")
        self.thumbnails_dir = os.path.join(self.assets_dir, config.THUMBNAILS_DIR)
        archive = os.path.join(self.assets_dir, config.THUMBNAILS_ARCHIVE)
        if not os.path.isdir(self.thumbnails_dir) and os.path.isfile(archive):
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(self.thumbnails_dir)

        # Always use the same encoder the catalog was embedded with.
        self.model, self.device = load_encoder(self.model_info["model_name"])
        self.transform = build_transform(self.model_info.get("image_size", config.IMAGE_SIZE))
        self.cosine = torch.nn.CosineSimilarity(dim=-1)

    @staticmethod
    def _open(image):
        """Accept a PIL image or a file path / file-like object."""
        if isinstance(image, Image.Image):
            return image
        with Image.open(image) as img:
            img.load()
            return img

    def embed_image(self, image):
        """Any input image -> (D,) unit-length embedding."""
        pixel_values = self.transform(self._open(image)).unsqueeze(0)
        return embed_tensors(self.model, self.device, pixel_values)[0]

    def cosine_similarity(self, image_a, image_b):
        """Output function (1): cosine similarity score between two images (-1 to 1, higher = more similar)."""
        return float(self.cosine(self.embed_image(image_a), self.embed_image(image_b)))

    def recommend(self, image, top_n=config.DEFAULT_TOP_N):
        """Output function (2): the top_n most similar catalog images for any input image.

        Returns a list of dicts (best first) with the catalog row's fields
        plus "rank" and "score" (cosine similarity to the input image).
        """
        query = self.embed_image(image)
        scores = self.cosine(self.embeddings, query.unsqueeze(0))  # (N,) -- same metric as (1)
        top_n = min(top_n, len(scores))
        top_scores, top_idx = torch.topk(scores, top_n)

        results = []
        for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_idx.tolist()), start=1):
            row = self.catalog.iloc[idx].to_dict()
            row.update({"rank": rank, "score": round(score, 4)})
            results.append(row)
        return results

    def thumbnail_path(self, clean_filename):
        return os.path.join(self.thumbnails_dir, clean_filename)
