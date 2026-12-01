"""Score fetched articles with the model and store them in the database."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Article
from app.predictor import predict


def ingest_articles(session: Session, articles: list[dict]) -> dict:
    """Store new articles with the model's prediction. Returns counts.

    ModelNotFoundError is not caught here: with no trained model nothing
    can be scored, and the caller should say so.
    """
    counts = {"fetched": len(articles), "added": 0, "duplicates": 0, "too_short": 0}
    ids = [a["external_id"] for a in articles]
    seen = set(session.scalars(select(Article.external_id).where(Article.external_id.in_(ids))))

    for a in articles:
        if a["external_id"] in seen:
            counts["duplicates"] += 1
            continue
        try:
            result = predict(a["body"])
        except ValueError:  # fewer words than MIN_WORDS
            counts["too_short"] += 1
            continue
        session.add(
            Article(
                external_id=a["external_id"],
                url=a["url"],
                title=a["title"],
                body=a["body"],
                published_at=a["published_at"],
                section=a.get("section"),
                model_label=result["label"],
                prob_real=result["probability_real"],
                prob_fake=result["probability_fake"],
            )
        )
        seen.add(a["external_id"])
        counts["added"] += 1

    session.commit()
    return counts
