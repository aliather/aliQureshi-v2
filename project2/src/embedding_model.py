"""
embedding_model.py

Single shared implementation of "load the image encoder" and "turn
preprocessed image tensors into embeddings". model_building.py (catalog
embeddings) and recommender.py (query images, used by the API) both import
this, so catalog and query embeddings always come from the same model.

The encoder is the vision half of OpenAI's CLIP ViT-B/32, used as-is
(pre-trained, no fine-tuning): an unsupervised approach, since no labels
are needed. CLIP was trained on hundreds of millions of image-text pairs,
so its embedding space captures garment type, colour, pattern and style,
which is exactly what "visually similar" means for clothing. Only the
vision tower is loaded (not the text tower), roughly halving memory use.
"""

import torch
import torch.nn.functional as F
from transformers import CLIPVisionModelWithProjection

from src import config

# One thread is plenty for single-image queries on a small hosting instance,
# and avoids extra threads competing for memory. The batch pipeline sets its
# own thread count (see model_building.py).
torch.set_num_threads(1)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_encoder(model_name=config.DEFAULT_MODEL_NAME, device=None):
    """Load the pre-trained CLIP vision encoder in eval mode."""
    device = device or get_device()
    # low_cpu_mem_usage avoids briefly holding two copies of the weights
    # while loading -- matters on a memory-constrained host.
    model = CLIPVisionModelWithProjection.from_pretrained(model_name, low_cpu_mem_usage=True).to(device)
    model.eval()
    return model, device


@torch.no_grad()
def embed_tensors(model, device, pixel_values):
    """(B, 3, 224, 224) normalised tensors -> (B, D) L2-normalised embeddings on CPU.

    Embeddings are unit length, so the cosine similarity between two images
    is simply the dot product of their embeddings.
    """
    outputs = model(pixel_values=pixel_values.to(device))
    return F.normalize(outputs.image_embeds, dim=-1).cpu()
