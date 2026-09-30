"""
api.py

Deploys the recommender as a web app, per the project spec's live
deployment requirements:
    - GET  /                  the web page (upload image -> preview ->
                              Recommend -> 5 results with similarity scores)
    - POST /recommend         multipart form with an "image" file (and an
                              optional "top_n", default 5); returns JSON:
                              {"results": [{"rank", "image_id", "score",
                              "image_url"}, ...]}
    - GET  /catalog/<file>    catalog thumbnails shown as results
    - GET  /health            simple liveness check for the host

The model assets (embeddings, catalog, thumbnails) are read from the
ASSETS_DIR environment variable: a local folder (default models/final) or a
Hugging Face Hub repo id. This module defines the `app` object; run it via
app_local.py (local dev) or app_deploy.py (hosting), not directly.
"""

import io
import os
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src import config
from src.recommender import Recommender

ASSETS_DIR = os.environ.get("ASSETS_DIR", config.FINAL_ASSETS_DIR)
STATIC_DIR = os.path.join(config.ROOT_DIR, "static")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_TOP_N = 20

app = FastAPI(title="Visual Product Recommendations")

recommender = Recommender(ASSETS_DIR)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/catalog", StaticFiles(directory=recommender.thumbnails_dir), name="catalog")


@app.get("/")
def serve_ui():
    """Serves the web page for uploading an image and viewing recommendations."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "catalog_size": len(recommender.catalog)}


@app.post("/recommend")
async def recommend(image: UploadFile = File(...), top_n: int = Form(config.DEFAULT_TOP_N)):
    if not 1 <= top_n <= MAX_TOP_N:
        raise HTTPException(status_code=422, detail=f"top_n must be between 1 and {MAX_TOP_N}.")

    data = await image.read()
    if not data:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large (maximum 10 MB).")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            query = img.copy()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail="The uploaded file is not a valid image (use JPG, PNG or WEBP).")

    results = recommender.recommend(query, top_n=top_n)
    return {
        "results": [
            {
                "rank": r["rank"],
                "image_id": r["image_id"],
                "score": r["score"],
                "image_url": f"/catalog/{quote(r['clean_filename'])}",
            }
            for r in results
        ]
    }
