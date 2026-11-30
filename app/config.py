"""Shared settings: one place to change paths, labels and thresholds."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
# Can be overridden with an environment variable (useful in Docker).
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "model.joblib"))

# Explicit label encoding, so "which column is real?" is never a guess.
LABEL_FAKE = 0
LABEL_REAL = 1
LABEL_NAMES = {LABEL_FAKE: "fake", LABEL_REAL: "real"}

# Texts shorter than this are too short for a meaningful prediction.
MIN_WORDS = 30

# If the winning class has less probability than this, we answer "uncertain"
# instead of pretending to know. 0.65 is an arbitrary starting point, not science.
UNCERTAIN_BELOW = 0.65
