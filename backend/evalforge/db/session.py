"""Database engine and session management."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from evalforge.config import get_settings
from evalforge.db.models import Base


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    url = database_url or get_settings().evalforge_database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


_default_engine: Engine | None = None
_default_session_factory: sessionmaker[Session] | None = None


def create_session_factory(database_url: str | None = None) -> tuple[Engine, sessionmaker[Session]]:
    engine = build_engine(database_url)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return engine, factory


def configure_database(database_url: str | None = None) -> sessionmaker[Session]:
    """Initialize global engine and session factory (supports override for tests/CLI)."""
    global _default_engine, _default_session_factory
    _default_engine, _default_session_factory = create_session_factory(database_url)
    return _default_session_factory


def get_session_factory() -> sessionmaker[Session]:
    global _default_session_factory
    if _default_session_factory is None:
        configure_database()
    assert _default_session_factory is not None
    return _default_session_factory


def init_db(database_url: str | None = None) -> None:
    """Create all tables if they do not exist."""
    if database_url is not None:
        configure_database(database_url)
    elif _default_engine is None:
        configure_database()
    assert _default_engine is not None
    Base.metadata.create_all(bind=_default_engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    factory = get_session_factory()
    session = factory()
    try:
        yield session
    finally:
        session.close()
