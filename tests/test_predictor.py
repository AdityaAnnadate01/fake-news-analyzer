import pytest

from app.predictor import ModelNotFoundError, load_model, predict
from app import config
from tests.conftest import FAKE_TEXT, REAL_TEXT


def test_real_and_fake_text_get_expected_labels(tiny_model):
    assert predict(REAL_TEXT)["label"] == "real"
    assert predict(FAKE_TEXT)["label"] == "fake"


def test_probabilities_sum_to_one(tiny_model):
    r = predict(REAL_TEXT)
    assert abs(r["probability_real"] + r["probability_fake"] - 1) < 0.001


def test_explain_returns_signals_pointing_the_right_way(tiny_model):
    signals = predict(REAL_TEXT, explain=True, top_k=3)["top_signals"]
    assert len(signals) == 3
    assert all(s["pushes_toward"] == "real" for s in signals)


def test_too_short_text_raises(tiny_model):
    with pytest.raises(ValueError):
        predict("far too short")


def test_missing_model_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "nope.joblib")
    load_model.cache_clear()
    with pytest.raises(ModelNotFoundError):
        predict(REAL_TEXT)
