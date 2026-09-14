# Project 1 — Radiology Findings Summarization: Documentation

## 1. Model Summary

- **Task**: Generate an IMPRESSION summary from the FINDINGS section of a chest X-ray report.
- **Base model**: `t5-small`
- **Fine-tuning approach**: Full fine-tuning via Hugging Face `Seq2SeqTrainer` on the FINDINGS -> IMPRESSION pairs from the NLM Open-i dataset, with a `"summarize: "` task prefix.
- **Training data size**: 2,712 cleaned report pairs total (707 exact duplicates removed before splitting), split into 2,197 train / 244 validation / 271 test.
- **Key hyperparameters used for the final model**: 4 epochs, batch size 8, learning rate 3e-4, seed 42 (pipeline defaults — confirm these match what you actually ran if you passed any custom flags).

## 2. Methodology

- Raw XML reports parsed to extract FINDINGS/IMPRESSION pairs; reports missing either field dropped.
- Text cleaned (whitespace normalization) and exact-duplicate pairs removed **before** splitting.
- Data split into **train / validation / test** (not train/test) — the test set is held out up front and used exactly once, for final evaluation only. The validation set is used during training for checkpoint selection.
- Model fine-tuned using teacher forcing on the IMPRESSION text as the target.

## 3. Results

- **Final ROUGE-1 F1 on the held-out test set**: **0.5407** (required minimum: 0.30 — cleared comfortably)
- **Test set size**: 271 examples, evaluated exactly once, after training was complete.
- **Sample predictions** (from the project spec's fixed sample findings):

  | # | Findings (input) | Generated Impression |
  |---|---|---|
  | 1 | The trachea is midline. The cardiomediastinal silhouette is normal. The lungs are clear, without evidence of acute infiltrate or effusion. There is no pneumothorax. The visualized bony structures reveal no acute abnormalities. | No acute cardiopulmonary abnormalities. |
  | 2 | The lungs are clear. Heart size and mediastinal contours are normal. No osseous abnormalities. | No acute cardiopulmonary abnormalities. |
  | 3 | AP and lateral views were obtained. Bibasilar atelectasis and small left-sided pleural effusion. Stable cardiomegaly. No pneumothorax. Mild pulmonary vascular congestion. | Bibasilar atelectasis and small left-sided pleural effusion. |

## 4. Limitations

- Trained on a relatively small, single-institution dataset (Indiana University chest X-ray reports); may not generalize well to other report styles, modalities, or institutions.
- Samples 1 and 2 both produced the identical generic impression "No acute cardiopulmonary abnormalities" despite slightly different findings text — the model appears to default to this common phrase for normal-sounding findings rather than always tailoring wording, which is worth watching for on genuinely normal-but-distinct cases.
- `t5-small` was used for fast iteration; a larger T5 variant may improve ROUGE-1 further at the cost of training/inference time.
- The de-identification placeholder tokens (`XXXX`) in the source data are left in place rather than resolved, since the original values aren't available.

## 5. API

- **Endpoint**: `POST /summarize`
- **Request body**: `{"findings": "<radiology findings text>"}`
- **Response body**: `{"impression": "<generated impression>"}`
- **Error handling**: missing/empty `findings` returns HTTP 422 with `{"error": "..."}`
- **Web interface**: `GET /` serves a simple form for manual use.

## 6. Deployment

- **Hosting platform used**: Render (Standard instance, 2GB RAM)
- **Live URL**: https://aliqureshi.onrender.com
- **Start command**: `python app_deploy.py`
- **Model hosting**: fine-tuned weights hosted on the Hugging Face Hub (`aliaq/radiology-findings-summarizer`) and downloaded by the API at startup via the `MODEL_DIR` environment variable, rather than bundled into the deployment.
