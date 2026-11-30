"""Load the trained model and turn a text into a prediction."""
from functools import lru_cache
from pathlib import Path

import joblib

from app import config
from app.explain import top_signals
from app.preprocess import clean_text

DISCLAIMER = (
    "This estimates how much the text resembles articles labelled fake or real in "
    "the training data. It does not verify facts."
)


class ModelNotFoundError(RuntimeError):
    """Raised when no trained model exists yet (run `python -m training.train`)."""


@lru_cache(maxsize=4)
def load_model(path: Path):
    if not path.exists():
        raise ModelNotFoundError(f"No trained model at {path}. Run: python -m training.train")
    return joblib.load(path)


def predict(text: str, explain: bool = False, top_k: int = 5, model_path=None) -> dict:
    """Return label, probabilities and a disclaimer for `text`.

    Raises ValueError if the text is too short, ModelNotFoundError if untrained.
    Real errors, never a made-up 0.5 like the old project returned.
    """
    cleaned = clean_text(text)
    word_count = len(cleaned.split())
    if word_count < config.MIN_WORDS:
        raise ValueError(f"Text too short: {word_count} words (need at least {config.MIN_WORDS}).")

    # config.MODEL_PATH is read at call time so tests can point it elsewhere.
    model = load_model(Path(model_path) if model_path else config.MODEL_PATH)
    proba = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)  # look the column up; never assume index 1
    p_real = float(proba[classes.index(config.LABEL_REAL)])
    p_fake = float(proba[classes.index(config.LABEL_FAKE)])

    if max(p_real, p_fake) < config.UNCERTAIN_BELOW:
        label = "uncertain"
    else:
        label = "real" if p_real > p_fake else "fake"

    result = {
        "label": label,
        "probability_real": round(p_real, 4),
        "probability_fake": round(p_fake, 4),
        "word_count": word_count,
        "disclaimer": DISCLAIMER,
    }
    if explain:
        result["top_signals"] = top_signals(model, cleaned, top_k)
    return result
