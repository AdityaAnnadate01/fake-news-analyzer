"""Explain a prediction: which words pushed it toward fake or real?

Works for linear models (our default, logistic regression). For each word in
the article we multiply its TF-IDF weight by the model's coefficient for that
word. Positive = pushes toward REAL, negative = pushes toward FAKE.

Important: this explains what the MODEL used, not what is true. If a top
signal is a style word like "said", the model is judging style.
"""
from app.config import LABEL_FAKE, LABEL_REAL


def top_signals(model, cleaned_text: str, top_k: int = 5) -> list[dict]:
    try:
        tfidf = model.named_steps["tfidf"]
        clf = model.named_steps["clf"]
    except (AttributeError, KeyError):
        return []
    if not hasattr(clf, "coef_") or list(clf.classes_) != [LABEL_FAKE, LABEL_REAL]:
        return []  # e.g. random forest: no per-word coefficients

    row = tfidf.transform([cleaned_text]).tocsr()
    if row.nnz == 0:
        return []
    names = tfidf.get_feature_names_out()
    cols = row.indices
    contributions = row.data * clf.coef_[0][cols]  # tfidf value x coefficient

    order = abs(contributions).argsort()[::-1][:top_k]
    return [
        {
            "term": str(names[cols[i]]),
            "pushes_toward": "real" if contributions[i] > 0 else "fake",
            "weight": round(float(abs(contributions[i])), 4),
        }
        for i in order
    ]
