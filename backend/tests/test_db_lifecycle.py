from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app

DATABASE_URL = "postgresql+psycopg://careerpilot:example-only@localhost:5435/careerpilot"


@pytest.fixture
def database_dependencies(monkeypatch):
    engine_factory = Mock()
    session_factory = Mock()

    monkeypatch.setattr(
        "app.main.create_database_engine",
        engine_factory,
        raising=False,
    )

    monkeypatch.setattr(
        "app.main.create_session_factory",
        session_factory,
        raising=False,
    )

    monkeypatch.setattr(
        "app.main.configure_logging",
        Mock(),
    )

    return engine_factory, session_factory


def test_application_initializes_and_disposes_database_resources(
    database_dependencies,
):
    engine_factory, session_factory = database_dependencies

    settings = Settings(
        _env_file=None,
        database_url=SecretStr(DATABASE_URL),
    )

    application = create_app(settings)

    engine_factory.assert_not_called()
    session_factory.assert_not_called()

    with TestClient(application):
        engine_factory.assert_called_once_with(settings)

        session_factory.assert_called_once_with(engine_factory.return_value)

        assert application.state.database_engine is engine_factory.return_value
        assert application.state.session_factory is session_factory.return_value

        engine_factory.return_value.dispose.assert_not_called()

    engine_factory.return_value.dispose.assert_called_once_with()

    assert application.state.database_engine is None
    assert application.state.session_factory is None


def test_application_skips_database_initialization_when_unconfigured(
    database_dependencies,
):
    engine_factory, session_factory = database_dependencies

    settings = Settings(
        _env_file=None,
        database_url=None,
    )

    application = create_app(settings)

    with TestClient(application) as client:
        assert client.get("/health").status_code == 200
        assert application.state.database_engine is None
        assert application.state.session_factory is None

    engine_factory.assert_not_called()
    session_factory.assert_not_called()


def test_application_disposes_engine_when_session_factory_fails(
    database_dependencies,
):
    engine_factory, session_factory = database_dependencies

    session_factory.side_effect = RuntimeError("Synthetic session creation failure")

    settings = Settings(
        _env_file=None,
        database_url=SecretStr(DATABASE_URL),
    )

    application = create_app(settings)

    with (
        pytest.raises(
            RuntimeError,
            match="Synthetic session creation failure",
        ),
        TestClient(application),
    ):
        pass

    engine_factory.return_value.dispose.assert_called_once_with()

    assert application.state.database_engine is None
    assert application.state.session_factory is None
