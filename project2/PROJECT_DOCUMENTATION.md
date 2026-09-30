# Project 2 — Visual Product Recommendations: Documentation

> Numbers marked **[run]** are written by `python run_pipeline.py` to
> `data/processed/removed_images.csv` and `docs/evaluation.json`. Copy them in
> after the final run so this page matches the deployed model.

## Model summary

The recommender uses the image encoder of OpenAI's pre-trained **CLIP ViT-B/32**
vision transformer as-is, with no fine-tuning, so the approach is fully
unsupervised. CLIP learned from hundreds of millions of image-text pairs, so its
embeddings capture garment type, colour, pattern and style without needing
labels. **Processing and cleaning:** every file in the Kaggle `images` folder was
checked to see whether it decodes. Unreadable, non-image, tiny (<64 px) and blank
files were removed, along with exact duplicates (identical MD5) and near
duplicates (64-bit perceptual hash within 4 bits, confirmed by near-identical
pixels on a 32x32 colour thumbnail, so that colour variants and different
garments with a similar silhouette are kept). This left
**[run] N** of **[run] M** images; every removal and its reason is logged in
`removed_images.csv`. Kept images were converted to RGB (transparency flattened
onto white) and capped at 512 px. **Feature creation:** a torchvision chain pads
each image to a square (instead of cropping, so hems and shoulders survive),
resizes it to 224 px with bicubic resampling, centre-crops it, and normalises it
with CLIP's mean and standard deviation. The same chain is applied to user
uploads. **Model:** every catalog image is embedded into a unit-length 512-d
vector, and the embeddings are saved to `embeddings.npy`. A query image is
embedded the same way, and the top N catalog images by cosine similarity are
returned. Across the **[run] T** test images, the mean top-1 score was
**[run]** and the mean top-5 score was **[run]**, and **[run] %** of all top-5
scores were above the 0.7 target. The figure below shows the top 5
recommendations for one test image.

![Sample output: input image and its 5 most similar products with cosine similarity scores](docs/sample_output.png)

## Limitations and future improvements

CLIP judges similarity from the whole photo, so background, pose, a model wearing
the item, or several garments in one shot can pull results away from the item
the user cares about. CLIP embeddings of any two garment photos already
score fairly high, so a score above 0.7 alone doesn't guarantee a good match, and the evaluation has no ground truth, only score statistics and
visual inspection. Retrieval is an exact comparison against every catalog
embedding, which is fast at this catalog size but would need an approximate
nearest-neighbour index (e.g. FAISS) for a much larger catalog. Improvements:
segment or crop the garment before embedding; check whether the
dataset's `picture_triplets.csv` encodes visual similarity, and if so use it to
fine-tune the encoder contrastively and as a labelled evaluation; try a
larger encoder (CLIP ViT-L/14, FashionCLIP); and let users filter results by
category, size or price using `outfits.csv`.
