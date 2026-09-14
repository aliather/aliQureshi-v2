# Project 1 — Radiology Findings Summarization: Documentation

> **Fill in every `[ FILL IN ]` marker below with your actual results after
> running `python run_pipeline.py` with the corrected train/validation/test
> split. Do not submit this file with any placeholders remaining — that was
> Issue 5's finding on the previous submission.**

## 1. Model Summary

- **Task**: Generate an IMPRESSION summary from the FINDINGS section of a chest X-ray report.
- **Base model**: `[ FILL IN — e.g. t5-small ]`
- **Fine-tuning approach**: Full fine-tuning via Hugging Face `Seq2SeqTrainer` on the FINDINGS -> IMPRESSION pairs from the NLM Open-i dataset, with a `"summarize: "` task prefix.
- **Training data size**: `[ FILL IN — train / validation / test row counts ]`
- **Key hyperparameters used for the final model**: `[ FILL IN — epochs, batch size, learning rate, seed ]`

## 2. Methodology

- Raw XML reports parsed to extract FINDINGS/IMPRESSION pairs; reports missing either field dropped.
- Text cleaned (whitespace normalization) and exact-duplicate pairs removed **before** splitting.
- Data split into **train / validation / test** (not train/test) — the test set is held out up front and used exactly once, for final evaluation only. The validation set is used during training for checkpoint selection.
- Model fine-tuned using teacher forcing on the IMPRESSION text as the target.

## 3. Results

- **Final ROUGE-1 F1 on the held-out test set**: `[ FILL IN ]` (required minimum: 0.30)
- **Sample predictions** (from the project spec's fixed sample findings):

  | # | Findings (input) | Generated Impression |
  |---|---|---|
  | 1 | `[ FILL IN ]` | `[ FILL IN ]` |
  | 2 | `[ FILL IN ]` | `[ FILL IN ]` |
  | 3 | `[ FILL IN ]` | `[ FILL IN ]` |

  (Run `python -m src.model_evaluation` and copy the printed output here.)

## 4. Limitations

- `[ FILL IN — carry over/expand on the Limitations section in README.md once you have real results to reference, e.g. any qualitative failure modes you observed in the sample predictions ]`

## 5. API

- **Endpoint**: `POST /summarize`
- **Request body**: `{"findings": "<radiology findings text>"}`
- **Response body**: `{"impression": "<generated impression>"}`
- **Error handling**: missing/empty `findings` returns HTTP 422 with `{"error": "..."}`
- **Web interface**: `GET /` serves a simple form for manual use.

## 6. Deployment

- **Hosting platform used**: `[ FILL IN — e.g. Render ]`
- **Live URL**: `[ FILL IN ]`
- **Start command**: `python app_deploy.py`
