# SpamShield hybrid API: deployment notes

These two files (`main.py`, `test_main.py`) belong in the **root** of the existing repository, next to `model_comparison.py`.

## Install and train

From the repository root, using Python 3.10+:

```bash
python -m pip install fastapi 'uvicorn[standard]' httpx pytest pandas numpy scikit-learn joblib matplotlib
python clean_data.py
python model_comparison.py
```

Inspect `results/model_comparison/report.json`. It must say:

```json
"selected_model": "Hybrid Logistic Regression"
```

The two required model outputs are:

- `results/model_comparison/spam_detector_model.pkl`
- `results/model_comparison/report.json`

Running `hybrid_log_regression.py` is optional: it produces diagnostics and does **not** create the model loaded by the API.

## Run tests and API

```bash
python -m pytest test_main.py -q
python -m uvicorn main:app --reload
```

Visit `http://127.0.0.1:8000/docs`, open **POST /predict**, click **Try it out**, and submit:

```json
{"text": "Congratulations! Claim your free prize now."}
```

An illustrative response shape (classification and probability depend on the real model):

```json
{
  "is_spam": 1,
  "label": "SPAM",
  "model": "Hybrid Logistic Regression",
  "spam_probability": 0.9523
}
```

**Important:** The numeric example is illustrative, not a measured outcome. `spam_probability` is the Logistic Regression model's uncalibrated probability, not proof that a message is malicious.

## Health and behavior

- `GET /` responds with endpoint information, even before training.
- `GET /health` responds with `200` when the hybrid artifact is available and `503` otherwise.
- `POST /predict` accepts `{"text":"..."}`; empty text returns `422`, a missing or wrong model returns `503`.
- The API reproduces the data loader's HTML entity decoding. Lowercasing and n-gram extraction are handled by the saved sklearn Pipeline.
- Restart the server after retraining to reload the cached model.
- Optionally set `SPAMSHIELD_MODEL_PATH` to point to a trusted model file; a matching `report.json` must be adjacent.
- Never load a joblib file from an untrusted source.

## GitHub guidance

Commit `main.py` and `test_main.py`. For reproducibility, commit verified metric tables and figures, but normally exclude `.pkl` files and message-level error exports. The clone's user should run `python model_comparison.py` to regenerate the trained artifact.
