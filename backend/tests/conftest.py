"""Shared pytest fixtures with isolated temporary SQLite databases."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from evalforge.api.main import create_app
from evalforge.config import get_settings
from evalforge.db.session import get_session_factory, init_db


@pytest.fixture()
def temp_db_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_file = tmp_path / "test_evalforge.db"
    url = f"sqlite:///{db_file}"
    monkeypatch.setenv("EVALFORGE_DATABASE_URL", url)
    monkeypatch.setenv("EVALFORGE_AUTO_SEED", "false")
    get_settings.cache_clear()
    init_db(url)
    return url


@pytest.fixture()
def db_session(temp_db_url: str) -> Generator[Session, None, None]:
    factory = get_session_factory()
    with factory() as session:
        yield session


@pytest.fixture()
def api_client(temp_db_url: str) -> Generator[TestClient, None, None]:
    app = create_app()
    with TestClient(app) as client:
        yield client
