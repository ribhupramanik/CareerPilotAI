from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_create_app_returns_fastapi_instance():
    settings = Settings(_env_file=None)

    application = create_app(settings)

    assert isinstance(application, FastAPI)


def test_create_app_uses_provided_settings():
    settings = Settings(
        _env_file=None,
        app_name="CareerPilot Test",
        app_version="1.2.3",
        debug=True,
    )

    application = create_app(settings)

    assert application.title == "CareerPilot Test"
    assert application.version == "1.2.3"
    assert application.debug is True


def test_health_endpoint_uses_configured_service_name():
    settings = Settings(
        _env_file=None,
        service_name="careerpilot-test-api",
    )

    application = create_app(settings)
    client = TestClient(application)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "careerpilot-test-api",
        "status": "healthy",
    }


def test_create_app_loads_environment_settings_when_none_provided(monkeypatch):
    monkeypatch.setenv("CAREERPILOT_APP_NAME", "CareerPilot Environment")
    monkeypatch.setenv("CAREERPILOT_APP_VERSION", "2.0.0")
    monkeypatch.setenv("CAREERPILOT_DEBUG", "false")

    application = create_app()

    assert application.title == "CareerPilot Environment"
    assert application.version == "2.0.0"
    assert application.debug is False
