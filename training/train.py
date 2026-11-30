"""Train the fake-news classifier and save it to models/.

Run from the project root:

    python -m training.train                 # logistic regression (default)
    python -m training.train --model rf      # random forest, for comparison

Expects data/Fake.csv and data/True.csv (ISOT "Fake and Real News" dataset,
columns: title, text, subject, date). See README for where to get it.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import (
    DATA_DIR,
    LABEL_FAKE,
    LABEL_NAMES,
    LABEL_REAL,
    MIN_WORDS,
    MODELS_DIR,
)
from app.preprocess import clean_text

RANDOM_STATE = 42


def load_dataset(data_dir: Path) -> pd.DataFrame:
    """Read Fake.csv and True.csv into one DataFrame with columns content, label."""
    fake_path, real_path = data_dir / "Fake.csv", data_dir / "True.csv"
    for p in (fake_path, real_path):
        if not p.exists():
            sys.exit(f"Missing {p}. Put Fake.csv and True.csv in {data_dir} (see README).")

    fake = pd.read_csv(fake_path)
    real = pd.read_csv(real_path)
    fake["label"] = LABEL_FAKE  # label comes from WHICH FILE the row is in
    real["label"] = LABEL_REAL
    df = pd.concat([fake, real], ignore_index=True)

    # Clean title and text separately so the "(Reuters)" dateline is still at
    # the start of the text when we strip it.
    title = df["title"].map(clean_text)
    body = df["text"].map(clean_text)
    df["content"] = (title + ". " + body).str.strip()

    before = len(df)
    df = df[df["content"].str.split().str.len() >= MIN_WORDS]
    df = df.drop_duplicates(subset="content")  # duplicates leak between train/test
    print(f"Rows: {before} loaded -> {len(df)} after dropping short/duplicate articles")
    print(df["label"].map(LABEL_NAMES).value_counts().to_string(), "\n")
    return df[["content", "label"]]


def build_pipeline(kind: str) -> Pipeline:
    # The vectorizer lives INSIDE the pipeline, so during training it only ever
    # sees the training split. That is what prevents data leakage.
    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9,
        sublinear_tf=True,
        max_features=50_000,
    )
    if kind == "logreg":
        clf = LogisticRegression(max_iter=1000)
    else:
        clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def show_top_features(pipeline: Pipeline, n: int = 15) -> None:
    """For logistic regression: which words push hardest toward each class?

    READ THIS OUTPUT. If the top words are things like 'said' or a news
    agency's name rather than meaningful content, the model is learning
    style/source, not truth.
    """
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return
    assert list(clf.classes_) == [LABEL_FAKE, LABEL_REAL]
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    order = clf.coef_[0].argsort()  # positive coefficient -> pushes toward REAL
    print(f"Top {n} words pushing toward FAKE:", ", ".join(names[order[:n]]))
    print(f"Top {n} words pushing toward REAL:", ", ".join(names[order[-n:][::-1]]), "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    df = load_dataset(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        df["content"], df["label"],
        test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE,
    )

    pipeline = build_pipeline(args.model)
    print(f"Training {args.model} on {len(X_train)} articles...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    names = [LABEL_NAMES[LABEL_FAKE], LABEL_NAMES[LABEL_REAL]]
    print(classification_report(y_test, y_pred, target_names=names))
    cm = confusion_matrix(y_test, y_pred, labels=[LABEL_FAKE, LABEL_REAL])
    print("Confusion matrix (rows = true, cols = predicted; order: fake, real)")
    print(cm, "\n")
    show_top_features(pipeline)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.out_dir / "model.joblib")
    metrics = {
        "model": args.model,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "report": classification_report(y_test, y_pred, target_names=names, output_dict=True),
        "confusion_matrix": cm.tolist(),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model and metrics to {args.out_dir}")


if __name__ == "__main__":
    main()
