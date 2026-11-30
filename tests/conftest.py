import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app import config
from app.predictor import load_model

REAL_WORDS = "senate committee budget official statement agreement minister policy report economy court government".split()
FAKE_WORDS = "shocking secret exposed hoax conspiracy outrage unbelievable viral elites coverup truth hidden".split()
REAL_TEXT = " ".join(REAL_WORDS * 3)  # 36 words
FAKE_TEXT = " ".join(FAKE_WORDS * 3)


def _rotations(words):
    return [" ".join((words[i:] + words[:i]) * 3) for i in range(len(words))]


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    """Train a tiny model on made-up text and point the app at it."""
    docs = _rotations(FAKE_WORDS) + _rotations(REAL_WORDS)
    labels = [config.LABEL_FAKE] * len(FAKE_WORDS) + [config.LABEL_REAL] * len(REAL_WORDS)
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(docs, labels)
    path = tmp_path / "model.joblib"
    joblib.dump(pipe, path)
    monkeypatch.setattr(config, "MODEL_PATH", path)
    load_model.cache_clear()
    yield path
    load_model.cache_clear()
