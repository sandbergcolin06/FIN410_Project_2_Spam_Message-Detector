"""SpamShield API serving the selected Hybrid Logistic Regression classifier.

Prerequisites (run from repository root):
    python clean_data.py
    python model_comparison.py
    python -m uvicorn main:app --reload

Interactive docs: http://127.0.0.1:8000/docs

The model artifact is written by model_comparison.py, NOT by the diagnostic
hybrid_log_regression.py script. The API verifies that the comparison selected
Hybrid Logistic Regression and that the artifact is actually a hybrid pipeline.

Optional configuration: SPAMSHIELD_MODEL_PATH may point to an alternate trusted
model file. Its sibling report.json must contain the matching selection record.
Only load artifacts you generated or trust: joblib/pickle can execute code.
"""

from __future__ import annotations

import html
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = REPO_ROOT / "results" / "model_comparison" / "spam_detector_model.pkl"
EXPECTED_MODEL = "Hybrid Logistic Regression"

app = FastAPI(
    title="SpamShield — SMS Spam Detection API",
    version="1.1.0",
    description=(
        "Classify text messages with the selected word + character TF-IDF "
        "Hybrid Logistic Regression pipeline."
    ),
)


class MessagePayload(BaseModel):
    """Request schema: one SMS text message."""

    text: str = Field(..., min_length=1, max_length=10000, description="Raw SMS text")


class PredictionResponse(BaseModel):
    """Prediction plus an uncalibrated model probability for spam."""

    is_spam: int  # Maintains the existing API contract: 0=ham, 1=spam.
    label: str
    model: str
    spam_probability: float


def get_model_path() -> Path:
    """Resolve the optional model path relative to the repository root."""
    configured = os.environ.get("SPAMSHIELD_MODEL_PATH", "").strip()
    if not configured:
        return DEFAULT_MODEL_PATH
    path = Path(configured).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


@lru_cache(maxsize=4)
def load_verified_hybrid(model_path_text: str) -> Pipeline:
    """Load one trusted saved model and verify selection and pipeline structure.

    The companion report.json was written by model_comparison.py. Restart the
    API after retraining to invalidate the in-memory cache.
    """
    model_path = Path(model_path_text)
    report_path = model_path.with_name("report.json")
    if not model_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(
            "Missing trained model or report.json. Run python model_comparison.py."
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("selected_model") != EXPECTED_MODEL:
        raise ValueError(
            f"Comparison selected {report.get('selected_model')!r}, not {EXPECTED_MODEL!r}. "
            "This endpoint is configured only for the selected hybrid model."
        )

    pipeline = joblib.load(model_path)
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Model artifact is not a scikit-learn Pipeline")

    features = pipeline.named_steps.get("features")
    classifier = pipeline.named_steps.get("classifier")
    if not isinstance(features, FeatureUnion) or not isinstance(classifier, LogisticRegression):
        raise ValueError("Artifact is not a hybrid Logistic Regression pipeline")
    transformer_map = dict(features.transformer_list)
    if set(transformer_map) != {"word_tfidf", "char_tfidf"}:
        raise ValueError("Artifact lacks the expected word and character feature branches")
    word_features = transformer_map["word_tfidf"]
    char_features = transformer_map["char_tfidf"]
    if not isinstance(word_features, TfidfVectorizer) or not isinstance(char_features, TfidfVectorizer):
        raise ValueError("Artifact's text feature branches are not TF-IDF vectorizers")
    if word_features.analyzer != "word" or char_features.analyzer != "char":
        raise ValueError("Artifact does not contain word and character TF-IDF")
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError("Artifact must use classes 0 (ham) and 1 (spam)")
    return pipeline


def require_model() -> Pipeline:
    """Turn a missing, incompatible, or unreadable model into HTTP 503."""
    try:
        return load_verified_hybrid(str(get_model_path()))
    except Exception as error:
        LOGGER.warning("SpamShield model not ready: %s", error)
        raise HTTPException(
            status_code=503,
            detail=(
                "Hybrid model unavailable or incompatible. Run 'python clean_data.py' "
                "and 'python model_comparison.py', check that the selected model is "
                "Hybrid Logistic Regression, and restart the API."
            ),
        ) from error


@app.get("/")
def root() -> dict:
    """List available endpoints; works before training."""
    return {
        "service": "SpamShield",
        "model_required": EXPECTED_MODEL,
        "documentation": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health():
    """Return 200 when the hybrid model is loaded, otherwise 503."""
    try:
        require_model()
    except HTTPException:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "model": EXPECTED_MODEL},
        )
    return {"status": "ready", "model": EXPECTED_MODEL}


@app.post("/predict", response_model=PredictionResponse)
def predict_sms(payload: MessagePayload) -> dict:
    """Predict ham/spam using the exact saved feature extraction pipeline.

    The training loader decodes HTML entities; replicate ONLY that input
    cleaning here. TF-IDF's lowercasing and tokenization remain in the pipeline.
    """
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="Message cannot be blank")
    text = html.unescape(payload.text)
    if not text.strip():
        raise HTTPException(status_code=422, detail="Message cannot be blank after HTML decoding")

    model = require_model()
    try:
        prediction = int(model.predict([text])[0])
        spam_probability = float(model.predict_proba([text])[0][1])
    except Exception as error:
        LOGGER.exception("Model prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from error
    if prediction not in (0, 1):
        raise HTTPException(status_code=500, detail="Model returned an unexpected label")
    return {
        "is_spam": prediction,
        "label": "SPAM" if prediction == 1 else "HAM",
        "model": EXPECTED_MODEL,
        "spam_probability": round(spam_probability, 4),
    }
