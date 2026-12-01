"""FastAPI app.   Run:  uvicorn app.main:app --reload   then open /docs"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import config, guardian
from app.db import get_session, init_db
from app.ingest import ingest_articles
from app.models import Article, utc_now
from app.predictor import ModelNotFoundError, predict
from app.schemas import (
    ArticleDetail,
    ArticleOut,
    IngestRequest,
    IngestResponse,
    LabelRequest,
    PredictRequest,
    PredictResponse,
    StatsResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # create tables on startup if missing
    yield


app = FastAPI(
    title="Fake News Analyzer",
    version="0.2.0",
    description=(
        "Estimates whether an article's text resembles articles labelled fake or real "
        "in the training data. It does NOT fact-check."
    ),
    lifespan=lifespan,
)

STATIC_DIR = config.PROJECT_ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    """The review page (Bootstrap + Chart.js)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_available": config.MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    # Plain `def` (not async): prediction is CPU work, FastAPI runs it in a thread pool.
    try:
        return predict(req.text, explain=req.explain)
    except ValueError as exc:  # e.g. text too short
        raise HTTPException(status_code=422, detail=str(exc))
    except ModelNotFoundError as exc:  # service is up but not trained yet
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/ingest", response_model=IngestResponse)
def ingest_endpoint(req: IngestRequest, session: Session = Depends(get_session)):
    """Fetch recent Guardian articles, score them with the model and store them."""
    if not config.GUARDIAN_API_KEY:
        raise HTTPException(status_code=503, detail="GUARDIAN_API_KEY is not set (see README).")
    try:
        articles = guardian.fetch_articles(req.query, req.limit, config.GUARDIAN_API_KEY)
    except guardian.GuardianError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    try:
        return ingest_articles(session, articles)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/articles", response_model=list[ArticleOut])
def list_articles(
    limit: int = Query(50, ge=1, le=200),
    reviewed: bool | None = Query(None, description="true = only reviewed, false = only unreviewed"),
    session: Session = Depends(get_session),
):
    query = select(Article).order_by(Article.id.desc()).limit(limit)
    if reviewed is True:
        query = query.where(Article.human_label.is_not(None))
    elif reviewed is False:
        query = query.where(Article.human_label.is_(None))
    return list(session.scalars(query))


@app.get("/articles/{article_id}", response_model=ArticleDetail)
def get_article(article_id: int, session: Session = Depends(get_session)):
    article = session.get(Article, article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return article


@app.post("/articles/{article_id}/label", response_model=ArticleOut)
def label_article(article_id: int, req: LabelRequest, session: Session = Depends(get_session)):
    """Record a human's verdict (after checking the article against reliable sources)."""
    article = session.get(Article, article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")
    article.human_label = req.label
    article.reviewed_at = utc_now()
    session.commit()
    return article


@app.get("/stats", response_model=StatsResponse)
def stats(session: Session = Depends(get_session)):
    total = session.scalar(select(func.count(Article.id))) or 0
    reviewed = session.scalar(
        select(func.count(Article.id)).where(Article.human_label.is_not(None))
    ) or 0
    model_labels = dict(
        session.execute(select(Article.model_label, func.count(Article.id)).group_by(Article.model_label)).all()
    )
    human_labels = dict(
        session.execute(
            select(Article.human_label, func.count(Article.id))
            .where(Article.human_label.is_not(None))
            .group_by(Article.human_label)
        ).all()
    )
    decided = session.scalar(
        select(func.count(Article.id)).where(
            Article.human_label.is_not(None), Article.model_label != "uncertain"
        )
    ) or 0
    agreed = session.scalar(
        select(func.count(Article.id)).where(
            Article.human_label.is_not(None), Article.model_label == Article.human_label
        )
    ) or 0
    rows = session.execute(
        select(Article.section, Article.model_label, func.count(Article.id)).group_by(
            Article.section, Article.model_label
        )
    ).all()
    sections: dict[str, dict[str, int]] = {}
    for section, label, n in rows:
        bucket = sections.setdefault(section or "unknown", {"fake": 0, "real": 0, "uncertain": 0})
        bucket[label] = bucket.get(label, 0) + n
    by_section = [
        {
            "section": name,
            "total": sum(c.values()),
            "fake": c["fake"],
            "real": c["real"],
            "uncertain": c["uncertain"],
            "fake_rate": round(c["fake"] / sum(c.values()), 4),
        }
        for name, c in sections.items()
    ]
    by_section.sort(key=lambda s: s["total"], reverse=True)
    return {
        "total": total,
        "reviewed": reviewed,
        "model_labels": model_labels,
        "human_labels": human_labels,
        "agreement_rate": round(agreed / decided, 4) if decided else None,
        "by_section": by_section,
    }
