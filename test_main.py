"""API integration tests using a tiny, synthetic trained hybrid pipeline.

Run from the repository root: python -m pytest test_main.py -q
These are functionality tests, not measurements of real-world model accuracy.
"""

import json

import joblib
import pytest
from fastapi.testclient import TestClient

import main
from model_comparison import build_models


@pytest.fixture
def client_with_hybrid(tmp_path, monkeypatch):
    messages = [
        "claim your free cash prize right now",
        "urgent reward winner call to collect money",
        "free entry prize click claim bonus",
        "claim instant money reward",
        "meeting tomorrow morning at campus",
        "can we go to lunch together today",
        "please bring the notebook to lecture",
        "see you at the library after class",
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    hybrid = build_models()["Hybrid Logistic Regression"]
    hybrid.fit(messages, labels)

    artifact = tmp_path / "spam_detector_model.pkl"
    joblib.dump(hybrid, artifact)
    (tmp_path / "report.json").write_text(
        json.dumps({"selected_model": "Hybrid Logistic Regression"}), encoding="utf-8"
    )
    monkeypatch.setenv("SPAMSHIELD_MODEL_PATH", str(artifact))
    main.load_verified_hybrid.cache_clear()
    yield TestClient(main.app)
    main.load_verified_hybrid.cache_clear()


def test_root_works_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("SPAMSHIELD_MODEL_PATH", str(tmp_path / "absent.pkl"))
    main.load_verified_hybrid.cache_clear()
    response = TestClient(main.app).get("/")
    assert response.status_code == 200
    assert response.json()["documentation"] == "/docs"


def test_health_ready(client_with_hybrid):
    response = client_with_hybrid.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model": "Hybrid Logistic Regression"}


def test_health_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("SPAMSHIELD_MODEL_PATH", str(tmp_path / "missing.pkl"))
    main.load_verified_hybrid.cache_clear()
    response = TestClient(main.app).get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_predict_spam(client_with_hybrid):
    response = client_with_hybrid.post("/predict", json={"text": "claim your free cash prize right now"})
    assert response.status_code == 200
    assert response.json()["model"] == "Hybrid Logistic Regression"
    assert response.json()["is_spam"] == 1
    assert response.json()["label"] == "SPAM"
    assert 0 <= response.json()["spam_probability"] <= 1


def test_predict_ham(client_with_hybrid):
    response = client_with_hybrid.post("/predict", json={"text": "see you at the library after class"})
    assert response.status_code == 200
    assert response.json()["is_spam"] == 0
    assert response.json()["label"] == "HAM"


def test_html_entities_handled_consistently(client_with_hybrid):
    a = client_with_hybrid.post("/predict", json={"text": "claim cash &amp; prize"})
    b = client_with_hybrid.post("/predict", json={"text": "claim cash & prize"})
    assert a.status_code == b.status_code == 200
    assert a.json()["spam_probability"] == b.json()["spam_probability"]


@pytest.mark.parametrize("text", ["", "  ", "\n\t  "])
def test_reject_blank_text(client_with_hybrid, text):
    assert client_with_hybrid.post("/predict", json={"text": text}).status_code == 422


def test_reject_missing_text(client_with_hybrid):
    assert client_with_hybrid.post("/predict", json={}).status_code == 422


def test_reject_long_text(client_with_hybrid):
    assert client_with_hybrid.post("/predict", json={"text": "a" * 10001}).status_code == 422


def test_reject_wrong_report_selection(client_with_hybrid, tmp_path):
    model_path = main.get_model_path()
    (model_path.parent / "report.json").write_text(
        json.dumps({"selected_model": "Linear SVM"}), encoding="utf-8"
    )
    main.load_verified_hybrid.cache_clear()
    assert client_with_hybrid.get("/health").status_code == 503
    assert client_with_hybrid.post("/predict", json={"text": "free cash"}).status_code == 503


def test_reject_non_hybrid_artifact(client_with_hybrid):
    model_path = main.get_model_path()
    (model_path.parent / "report.json").write_text(
        json.dumps({"selected_model": "Hybrid Logistic Regression"}), encoding="utf-8"
    )
    other = build_models()["Logistic Regression"]
    other.fit(["free prize", "win cash", "meet at five", "see you later"], [1, 1, 0, 0])
    joblib.dump(other, model_path)
    main.load_verified_hybrid.cache_clear()
    assert client_with_hybrid.get("/health").status_code == 503


def test_predict_without_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("SPAMSHIELD_MODEL_PATH", str(tmp_path / "missing.pkl"))
    main.load_verified_hybrid.cache_clear()
    response = TestClient(main.app).post("/predict", json={"text": "free cash"})
    assert response.status_code == 503
