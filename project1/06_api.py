"""
06_api.py

Deploys the fine-tuned model (model/final) behind a REST API, per the
project spec's deployment requirements:
    - Single endpoint, POST method.
    - Input: JSON body with a "findings" field (free-text radiology findings).
    - Output: JSON body with an "impression" field (generated summary).
    - Returns a clear error message if "findings" is missing/empty.

Uses FastAPI (chosen over Flask for built-in request validation via Pydantic,
which handles the "missing findings field" error case cleanly) and Uvicorn
as the ASGI server.

Local usage:
    uvicorn 06_api:app --host 0.0.0.0 --port 8000

Then, e.g.:
    curl -X POST http://localhost:8000/summarize \
        -H "Content-Type: application/json" \
        -d '{"findings": "The lungs are clear. Heart size is normal."}'

For hosting (e.g. Render/Fly.io), point the service's start command at:
    uvicorn 06_api:app --host 0.0.0.0 --port $PORT
"""

import os

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator
from transformers import T5ForConditionalGeneration, T5Tokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "model/final")
TASK_PREFIX = "summarize: "
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 48

app = FastAPI(title="Radiology Findings Summarization API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).to(device)
model.eval()


class FindingsRequest(BaseModel):
    findings: str

    @field_validator("findings")
    @classmethod
    def findings_must_not_be_blank(cls, value):
        if not value or not value.strip():
            raise ValueError("findings must not be empty")
        return value


@app.post("/summarize")
def summarize(request: FindingsRequest):
    inputs = tokenizer(
        TASK_PREFIX + request.findings,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=MAX_TARGET_LENGTH,
            num_beams=4,
            early_stopping=True,
        )

    impression = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return {"impression": impression}


@app.exception_handler(Exception)
async def generic_error_handler(request, exc):
    # Covers the missing/blank "findings" validation error above, and any
    # other unexpected failure, with a single consistent error shape.
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid or missing 'findings' field in request body."},
    )
