"""Database setup (SQLAlchemy 2.0). SQLite by default, PostgreSQL via DATABASE_URL."""
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app import config


class Base(DeclarativeBase):
    pass


def make_engine(url: str):
    # SQLite needs this flag because FastAPI may use a different thread per request.
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    return create_engine(url, **kwargs)


engine = make_engine(config.DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    """Create tables if they do not exist yet."""
    from app import models  # noqa: F401  (importing registers the tables)

    Base.metadata.create_all(engine)


def get_session():
    """FastAPI dependency: one database session per request."""
    with SessionLocal() as session:
        yield session
