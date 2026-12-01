import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app import config, guardian  # noqa: E402
from app.db import Base, get_session  # noqa: E402
from app.main import app  # noqa: E402
from tests.conftest import FAKE_TEXT, REAL_TEXT  # noqa: E402

ARTICLES = [
    {"external_id": "a1", "url": "u1", "title": "Real one", "body": REAL_TEXT, "published_at": None, "section": "Politics"},
    {"external_id": "a2", "url": "u2", "title": "Fake one", "body": FAKE_TEXT, "published_at": None, "section": "Sport"},
    {"external_id": "a3", "url": "u3", "title": "Too short", "body": "far too short", "published_at": None, "section": "Politics"},
]


@pytest.fixture
def client(tiny_model, tmp_path, monkeypatch):
    from app import models  # noqa: F401  (registers tables)

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'test.db').as_posix()}", connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    def override():
        with Session() as session:
            yield session

    app.dependency_overrides[get_session] = override
    monkeypatch.setattr(config, "GUARDIAN_API_KEY", "test-key")
    monkeypatch.setattr(guardian, "fetch_articles", lambda query, limit, api_key: ARTICLES)
    yield TestClient(app)
    app.dependency_overrides.clear()
    engine.dispose()


def test_ingest_scores_and_stores_articles(client):
    body = client.post("/ingest", json={"query": "politics", "limit": 3}).json()
    assert body == {"fetched": 3, "added": 2, "duplicates": 0, "too_short": 1}
    articles = client.get("/articles").json()
    assert {a["title"]: a["model_label"] for a in articles} == {"Real one": "real", "Fake one": "fake"}


def test_ingest_twice_does_not_duplicate(client):
    client.post("/ingest", json={})
    second = client.post("/ingest", json={}).json()
    assert second["added"] == 0 and second["duplicates"] == 2


def test_ingest_without_api_key_returns_503(client, monkeypatch):
    monkeypatch.setattr(config, "GUARDIAN_API_KEY", "")
    assert client.post("/ingest", json={}).status_code == 503


def test_ingest_guardian_failure_returns_502(client, monkeypatch):
    def boom(query, limit, api_key):
        raise guardian.GuardianError("Guardian API returned HTTP 500")

    monkeypatch.setattr(guardian, "fetch_articles", boom)
    assert client.post("/ingest", json={}).status_code == 502


def test_ingest_rejects_bad_limit(client):
    assert client.post("/ingest", json={"limit": 500}).status_code == 422


def test_label_article_and_stats(client):
    client.post("/ingest", json={})
    articles = {a["title"]: a for a in client.get("/articles").json()}
    real_id, fake_id = articles["Real one"]["id"], articles["Fake one"]["id"]

    assert client.post(f"/articles/{real_id}/label", json={"label": "real"}).json()["human_label"] == "real"
    client.post(f"/articles/{fake_id}/label", json={"label": "real"})  # model said fake, human says real

    stats = client.get("/stats").json()
    assert stats["total"] == 2 and stats["reviewed"] == 2
    assert stats["agreement_rate"] == 0.5
    assert stats["human_labels"] == {"real": 2}

    assert len(client.get("/articles?reviewed=false").json()) == 0
    assert len(client.get("/articles?reviewed=true").json()) == 2


def test_label_unknown_article_returns_404(client):
    assert client.post("/articles/999/label", json={"label": "fake"}).status_code == 404
    assert client.get("/articles/999").status_code == 404


def test_invalid_label_value_returns_422(client):
    client.post("/ingest", json={})
    assert client.post("/articles/1/label", json={"label": "maybe"}).status_code == 422


def test_stats_breaks_down_model_labels_by_section(client):
    client.post("/ingest", json={})
    by_section = {s["section"]: s for s in client.get("/stats").json()["by_section"]}
    assert by_section["Politics"]["total"] == 1 and by_section["Politics"]["fake_rate"] == 0.0
    assert by_section["Sport"]["total"] == 1 and by_section["Sport"]["fake_rate"] == 1.0
    assert client.get("/articles").json()[0]["section"] in {"Politics", "Sport"}
