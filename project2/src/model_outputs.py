"""
model_outputs.py

Stage 6: apply the output functions to test images.

    - Sample output (spec's "Model Outputs"): for one test image, find the
      top 5 most similar catalog images and plot the input image, the 5
      recommendations, and their cosine similarity scores. Saved to
      docs/sample_output.png for the documentation.
    - Evaluation: run every test image through the recommender and report how
      often the scores clear the spec's typical-similarity target of 0.7
      (top-1 score, mean top-5 score, share of top-5 scores >= 0.7).
      Saved to docs/evaluation.json, with per-image rows in
      docs/evaluation_per_image.csv.

Test images come from data/raw/test_images/ (the extracted test_images.zip);
they are never part of the catalog, so no query can match itself.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src import config
from src.image_utils import to_rgb
from src.recommender import Recommender


def list_test_images(test_dir=config.RAW_TEST_IMAGES_DIR):
    paths = []
    for dirpath, _, filenames in os.walk(test_dir):
        for filename in filenames:
            if filename.lower().endswith(config.VALID_EXTENSIONS) and not filename.startswith("."):
                paths.append(os.path.join(dirpath, filename))
    return sorted(paths)


def plot_recommendations(query_path, results, recommender, output_path=config.SAMPLE_OUTPUT_FIGURE):
    """Plot the input image and its recommendations, each titled with its cosine similarity."""
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(3 * (len(results) + 1), 3.8))
    with Image.open(query_path) as img:
        axes[0].imshow(to_rgb(img))
    axes[0].set_title("Input image", fontsize=11, fontweight="bold")

    for ax, result in zip(axes[1:], results):
        with Image.open(recommender.thumbnail_path(result["clean_filename"])) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"#{result['rank']}  cosine = {result['score']:.3f}", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Top {len(results)} visually similar products", fontsize=13)
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=110)
    plt.close(fig)
    print(f"Sample output figure saved to {output_path}")


def evaluate(recommender, test_paths, top_n=config.DEFAULT_TOP_N):
    rows, all_scores = [], []
    for path in test_paths:
        results = recommender.recommend(path, top_n=top_n)
        scores = [r["score"] for r in results]
        all_scores.extend(scores)
        rows.append(
            {
                "test_image": os.path.relpath(path, config.RAW_TEST_IMAGES_DIR),
                "top1_score": scores[0],
                "mean_topn_score": float(np.mean(scores)),
                "min_topn_score": scores[-1],
                "recommended_ids": ";".join(r["image_id"] for r in results),
            }
        )
    per_image = pd.DataFrame(rows)
    summary = {
        "model_name": recommender.model_info["model_name"],
        "catalog_size": len(recommender.catalog),
        "num_test_images": len(per_image),
        "top_n": top_n,
        "mean_top1_score": round(float(per_image["top1_score"].mean()), 4),
        "mean_topn_score": round(float(np.mean(all_scores)), 4),
        "median_topn_score": round(float(np.median(all_scores)), 4),
        "share_of_topn_scores_above_target": round(float(np.mean(np.array(all_scores) >= config.TARGET_SIMILARITY)), 4),
        "target_similarity": config.TARGET_SIMILARITY,
    }
    return summary, per_image


def main(test_image=None, top_n=config.DEFAULT_TOP_N, assets_dir=config.FINAL_ASSETS_DIR):
    test_paths = list_test_images()
    if test_image is None and not test_paths:
        raise FileNotFoundError(
            f"No test images found in {config.RAW_TEST_IMAGES_DIR}. Extract test_images.zip there "
            "(see README), or pass --test_image path/to/image.jpg"
        )

    recommender = Recommender(assets_dir)

    sample_path = test_image or test_paths[0]
    results = recommender.recommend(sample_path, top_n=top_n)
    print(f"\nTop {top_n} recommendations for {sample_path}:")
    for r in results:
        print(f"  #{r['rank']}  {r['image_id']:<40}  cosine similarity = {r['score']:.4f}")
    plot_recommendations(sample_path, results, recommender)

    if test_paths:
        summary, per_image = evaluate(recommender, test_paths, top_n=top_n)
        summary["sample_test_image"] = os.path.basename(sample_path)
        summary["sample_results"] = [{"image_id": r["image_id"], "score": r["score"]} for r in results]
        os.makedirs(config.DOCS_DIR, exist_ok=True)
        with open(config.EVALUATION_JSON, "w") as f:
            json.dump(summary, f, indent=2)
        per_image.to_csv(os.path.join(config.DOCS_DIR, "evaluation_per_image.csv"), index=False)
        print("\nEvaluation over all test images:")
        for key, value in summary.items():
            if key != "sample_results":
                print(f"  {key}: {value}")
        print(f"Saved to {config.EVALUATION_JSON}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot sample recommendations and evaluate on the test images.")
    parser.add_argument("--test_image", default=None, help="image for the sample figure (default: first test image)")
    parser.add_argument("--top_n", type=int, default=config.DEFAULT_TOP_N)
    args = parser.parse_args()
    main(args.test_image, args.top_n)
