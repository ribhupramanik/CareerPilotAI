from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app

DATABASE_URL = "postgresql+psycopg://careerpilot:example-only@localhost:5435/careerpilot"


@pytest.fixture
def readiness_dependencies(monkeypatch):
    engine_factory = Mock()
    session_factory = Mock()
    database_check = Mock()

    monkeypatch.setattr(
        "app.main.create_database_engine",
        engine_factory,
    )

    monkeypatch.setattr(
        "app.main.create_session_factory",
        session_factory,
    )

    monkeypatch.setattr(
        "app.main.check_database_connection",
        database_check,
        raising=False,
    )

    monkeypatch.setattr(
        "app.main.configure_logging",
        Mock(),
    )

    return engine_factory, database_check


@pytest.mark.parametrize(
    (
        "database_healthy",
        "expected_status_code",
        "expected_status",
        "expected_database_status",
    ),
    [
        (True, 200, "ready", "healthy"),
        (False, 503, "not_ready", "unavailable"),
    ],
)
def test_readiness_endpoint_reports_database_health(
    readiness_dependencies,
    database_healthy,
    expected_status_code,
    expected_status,
    expected_database_status,
):
    engine_factory, database_check = readiness_dependencies

    database_check.return_value = database_healthy

    settings = Settings(
        _env_file=None,
        service_name="careerpilot-test-api",
        database_url=SecretStr(DATABASE_URL),
    )

    application = create_app(settings)

    with TestClient(application) as client:
        health_response = client.get("/health")

        assert health_response.status_code == 200

        database_check.assert_not_called()

        response = client.get("/ready")

        assert response.status_code == expected_status_code

        assert response.json() == {
            "service": "careerpilot-test-api",
            "status": expected_status,
            "database": expected_database_status,
        }

        assert UUID(response.headers["X-Request-ID"]).version == 4

        database_check.assert_called_once_with(engine_factory.return_value)


def test_readiness_endpoint_returns_unavailable_when_database_unconfigured(
    readiness_dependencies,
):
    engine_factory, database_check = readiness_dependencies

    settings = Settings(
        _env_file=None,
        service_name="careerpilot-test-api",
        database_url=None,
    )

    application = create_app(settings)

    with TestClient(application) as client:
        response = client.get("/ready")

        assert response.status_code == 503

        assert response.json() == {
            "service": "careerpilot-test-api",
            "status": "not_ready",
            "database": "unavailable",
        }

    engine_factory.assert_not_called()
    database_check.assert_not_called()


def test_readiness_endpoint_returns_unavailable_before_startup(
    readiness_dependencies,
):
    engine_factory, database_check = readiness_dependencies

    settings = Settings(
        _env_file=None,
        database_url=SecretStr(DATABASE_URL),
    )

    application = create_app(settings)
    client = TestClient(application)

    try:
        response = client.get("/ready")

        assert response.status_code == 503
        assert response.json()["status"] == "not_ready"
        assert response.json()["database"] == "unavailable"
    finally:
        client.close()

    engine_factory.assert_not_called()
    database_check.assert_not_called()
