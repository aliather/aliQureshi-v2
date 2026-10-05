"""
feature_creation.py

Stage 3: the image transformation chain that turns a cleaned image into the
model's input tensor. The same chain is used for the catalog images
(model_building.py) and for user uploads (recommender.py / the API), so a
query image is always prepared exactly like the images it is compared to.

Chain:
    1. to_rgb         -- any mode -> RGB, transparency flattened onto white
    2. pad_to_square  -- pad (not crop) to a square, so long garments such as
                         dresses or coats keep their hem and shoulders
    3. Resize(224)    -- bicubic, as CLIP was trained with
    4. CenterCrop(224)
    5. ToTensor       -- HWC uint8 -> CHW float in [0, 1]
    6. Normalize      -- CLIP's own mean/std

Running this module directly saves a before/after figure of a few catalog
images to docs/transform_examples.png as a visual check of the chain.
"""

import argparse
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src import config
from src.image_utils import pad_to_square, to_rgb


def build_transform(image_size=config.IMAGE_SIZE):
    """The full preprocessing chain: PIL image (any mode/size) -> normalised tensor."""
    return transforms.Compose(
        [
            transforms.Lambda(to_rgb),
            transforms.Lambda(pad_to_square),
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(config.CLIP_MEAN, config.CLIP_STD),
        ]
    )


class CatalogImageDataset(Dataset):
    """Cleaned catalog images, returned as (tensor, row index) in catalog order."""

    def __init__(self, catalog, images_dir=config.CLEAN_IMAGES_DIR, transform=None):
        self.filenames = list(catalog["clean_filename"])
        self.images_dir = images_dir
        self.transform = transform or build_transform()

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        with Image.open(os.path.join(self.images_dir, self.filenames[idx])) as img:
            return self.transform(img), idx


def denormalize(tensor):
    """Undo Normalize so a transformed tensor can be displayed."""
    mean = torch.tensor(config.CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(config.CLIP_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def main(catalog_csv=config.CLEAN_CATALOG_CSV, n_examples=4, seed=config.DEFAULT_SEED):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    catalog = pd.read_csv(catalog_csv)
    sample = catalog.sample(n=min(n_examples, len(catalog)), random_state=seed)
    transform = build_transform()

    fig, axes = plt.subplots(2, len(sample), figsize=(3 * len(sample), 6), squeeze=False)
    for col, (_, row) in enumerate(sample.iterrows()):
        with Image.open(os.path.join(config.CLEAN_IMAGES_DIR, row["clean_filename"])) as img:
            axes[0, col].imshow(img.convert("RGB"))
            tensor = transform(img)
        axes[1, col].imshow(denormalize(tensor))
        axes[0, col].set_title(f"cleaned {img.size[0]}x{img.size[1]}", fontsize=9)
        axes[1, col].set_title(f"model input {tensor.shape[2]}x{tensor.shape[1]}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()

    os.makedirs(config.DOCS_DIR, exist_ok=True)
    output_path = os.path.join(config.DOCS_DIR, "transform_examples.png")
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    print(f"Transformation chain: {transform}")
    print(f"Before/after examples saved to {output_path}")


if __name__ == "__main__":
    argparse.ArgumentParser(description="Visual check of the image transformation chain.").parse_args()
    main()
