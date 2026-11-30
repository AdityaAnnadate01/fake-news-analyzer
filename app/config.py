"""Shared settings: one place to change paths, labels and thresholds."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load secrets and settings from a local .env file if python-dotenv is installed.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # optional dependency
    pass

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

# Database: SQLite file by default; set DATABASE_URL to use PostgreSQL later.
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'news.db').as_posix()}")

# Guardian Open Platform key (free developer key). Never commit this.
GUARDIAN_API_KEY = os.getenv("GUARDIAN_API_KEY", "")
