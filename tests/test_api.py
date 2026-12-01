import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
from app.main import app  # noqa: E402
from app.predictor import load_model  # noqa: E402
from tests.conftest import FAKE_TEXT, REAL_TEXT  # noqa: E402

client = TestClient(app)


def test_health():
    assert client.get("/health").status_code == 200


def test_predict_real(tiny_model):
    r = client.post("/predict", json={"text": REAL_TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "real"
    assert body["top_signals"]


def test_predict_without_explain(tiny_model):
    r = client.post("/predict", json={"text": FAKE_TEXT, "explain": False})
    assert r.status_code == 200
    assert r.json()["top_signals"] == []


def test_short_text_returns_422(tiny_model):
    assert client.post("/predict", json={"text": "too short"}).status_code == 422


def test_empty_body_returns_422(tiny_model):
    assert client.post("/predict", json={}).status_code == 422


def test_missing_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "nope.joblib")
    load_model.cache_clear()
    assert client.post("/predict", json={"text": REAL_TEXT}).status_code == 503


def test_index_page_is_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Fake News Analyzer" in r.text
