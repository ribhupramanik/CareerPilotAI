from unittest.mock import Mock

import pytest
from pydantic import SecretStr
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory

LOCAL_DATABASE_URL = "postgresql+psycopg://careerpilot:example-only@localhost:5435/careerpilot"

REMOTE_DATABASE_URL = (
    "postgresql://careerpilot:example-only@example.com/careerpilot?sslmode=require"
)


@pytest.mark.parametrize(
    ("database_url", "expected_sslmode"),
    [
        (LOCAL_DATABASE_URL, None),
        (REMOTE_DATABASE_URL, "require"),
    ],
)
def test_create_database_engine_uses_psycopg(database_url, expected_sslmode):
    settings = Settings(
        _env_file=None,
        database_url=SecretStr(database_url),
    )

    engine = create_database_engine(settings)

    try:
        assert isinstance(engine, Engine)
        assert engine.url.drivername == "postgresql+psycopg"
        assert engine.url.database == "careerpilot"
        assert engine.url.query.get("sslmode") == expected_sslmode
        assert "example-only" not in str(engine.url)
    finally:
        engine.dispose()


def test_create_database_engine_requires_database_url():
    settings = Settings(
        _env_file=None,
        database_url=None,
    )

    with pytest.raises(ValueError, match="Database URL is not configured"):
        create_database_engine(settings)


def test_create_database_engine_configures_connection_pool(monkeypatch):
    create_engine_mock = Mock()

    monkeypatch.setattr(
        "app.db.session.create_engine",
        create_engine_mock,
    )

    settings = Settings(
        _env_file=None,
        database_url=SecretStr(LOCAL_DATABASE_URL),
    )

    engine = create_database_engine(settings)

    assert engine is create_engine_mock.return_value

    create_engine_mock.assert_called_once()

    _, kwargs = create_engine_mock.call_args

    assert kwargs["pool_pre_ping"] is True
    assert kwargs["pool_size"] == 3
    assert kwargs["max_overflow"] == 2
    assert kwargs["pool_timeout"] == 10
    assert kwargs["hide_parameters"] is True
    assert kwargs["echo"] is False
    assert kwargs["connect_args"] == {"connect_timeout": 5}


def test_create_session_factory_returns_configured_session():
    settings = Settings(
        _env_file=None,
        database_url=SecretStr(LOCAL_DATABASE_URL),
    )

    engine = create_database_engine(settings)

    try:
        factory = create_session_factory(engine)

        with factory() as session:
            assert isinstance(session, Session)
            assert session.get_bind() is engine
            assert session.autoflush is False
            assert session.expire_on_commit is False
            assert session.in_transaction() is False
    finally:
        engine.dispose()
