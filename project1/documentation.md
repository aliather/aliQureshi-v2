# Project 1: Summarising Medical Text — Documentation

## Model Summary

This project fine-tunes a pre-trained **T5-small** sequence-to-sequence model to summarize
free-text radiology findings into a concise impression. Data preparation involved parsing
[NUMBER] chest X-ray report XML files from the NLM/Indiana University Open-i dataset,
extracting the `FINDINGS` and `IMPRESSION` fields, and dropping reports missing either field.
Cleaning collapsed repeated whitespace and removed exact-duplicate (findings, impression)
pairs prior to splitting, to prevent train/test leakage; the built-in `XXXX` de-identification
tokens were left in place to preserve sentence grammar. Data was split 90/10 into train/test
sets with a fixed random seed (42) for reproducibility. Inputs were tokenized with the T5
tokenizer using the standard `"summarize: "` task prefix, with max lengths of 128 (input) and
48 (target) tokens chosen from the dataset's word-count distribution. The model was fine-tuned
using Hugging Face's `Seq2SeqTrainer` for [X] epochs, batch size [X], learning rate [X], selecting
the checkpoint with the best evaluation loss. On the held-out test set, the model achieved a
ROUGE1 F1 score of **[0.XX]** (minimum required: 0.30).

## Limitations and Recommendations for Improvement

[Fill in after running training, e.g.:] The model was fine-tuned on a single consumer
CPU/GPU, which constrained the choice to T5-small (60M parameters) rather than a larger
variant, and limited the number of training epochs and batch size that could be used within
a reasonable runtime. No systematic hyperparameter search was performed beyond [X]; a full
implementation with access to multiple GPUs could use a larger base model (e.g. T5-base or
T5-large), larger batch sizes, and a proper hyperparameter sweep (learning rate, epochs,
beam width) to improve summary quality and ROUGE score further. Additionally, the dataset's
`XXXX` de-identification placeholders occasionally appear in generated outputs verbatim,
which could be handled with a post-processing step if cleaner output text is required.

## REST API Documentation

Summarizes free-text radiology findings into a concise clinical impression.

**URL:** `https://<your-deployed-service>.onrender.com/summarize` *(replace with your live URL after deployment)*

**Method:** POST

**Authentication required:** NO

**Data example**

```json
{
  "findings": "The lungs are clear. Heart size and mediastinal contours are normal. No osseous abnormalities."
}
```

**Success Response**

Code: `200 OK`

Content example:
```json
{
  "impression": "No acute cardiopulmonary abnormality."
}
```

**Error Response**

Condition: The `findings` field is missing, empty, or blank in the request body.

Code: `422 Unprocessable Entity`

Content:
```json
{
  "error": "Invalid or missing 'findings' field in request body."
}
```
