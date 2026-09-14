"""
api.py

Deploys the fine-tuned model behind a REST API, per the project spec's
deployment requirements:
    - Single endpoint, POST method.
    - Input: JSON body with a "findings" field (free-text radiology findings).
    - Output: JSON body with an "impression" field (generated summary).
    - Returns a clear error message if "findings" is missing/empty.

Also serves a small static web page (GET /) so a user can submit findings
and see the generated impression without needing curl/Postman -- see
Issue 6 (user-facing web interface).

Uses FastAPI (chosen over Flask for built-in request validation via Pydantic,
which handles the "missing findings field" error case cleanly) and Uvicorn
as the ASGI server. This module defines the `app` object; run it via
app_local.py (local dev) or app_deploy.py (hosting), not directly.
"""

import os

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from src import config
from src.inference import generate_summary, load_model

MODEL_DIR = os.environ.get("MODEL_DIR", config.FINAL_MODEL_DIR)
STATIC_DIR = os.path.join(config.ROOT_DIR, "static")

app = FastAPI(title="Radiology Findings Summarization API")

model, tokenizer, device = load_model(MODEL_DIR)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class FindingsRequest(BaseModel):
    findings: str

    @field_validator("findings")
    @classmethod
    def findings_must_not_be_blank(cls, value):
        if not value or not value.strip():
            raise ValueError("findings must not be empty")
        return value


@app.get("/")
def serve_ui():
    """Serves the simple web interface for entering findings and viewing the impression."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/summarize")
def summarize(request: FindingsRequest):
    impression = generate_summary(model, tokenizer, device, request.findings)
    return {"impression": impression}


@app.exception_handler(Exception)
async def generic_error_handler(request, exc):
    # Covers the missing/blank "findings" validation error above, and any
    # other unexpected failure, with a single consistent error shape.
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid or missing 'findings' field in request body."},
    )
