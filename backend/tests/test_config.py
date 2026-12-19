import os

import pytest
from pydantic import ValidationError

from app.core.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings_environment(monkeypatch):
    for name in os.environ:
        if name.upper().startswith("CAREERPILOT_"):
            monkeypatch.delenv(name, raising=False)


def test_settings_have_correct_defaults():
    settings = Settings(_env_file=None)

    assert settings.app_name == "CareerPilot AI"
    assert settings.service_name == "careerpilot-api"
    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is False


def test_settings_can_be_overridden_by_environment_variables(monkeypatch):
    monkeypatch.setenv("CAREERPILOT_APP_NAME", "CareerPilot Test")
    monkeypatch.setenv("CAREERPILOT_SERVICE_NAME", "careerpilot-test-api")
    monkeypatch.setenv("CAREERPILOT_APP_VERSION", "1.0.0")
    monkeypatch.setenv("CAREERPILOT_ENVIRONMENT", "production")
    monkeypatch.setenv("CAREERPILOT_DEBUG", "true")

    settings = Settings(_env_file=None)

    assert settings.app_name == "CareerPilot Test"
    assert settings.service_name == "careerpilot-test-api"
    assert settings.app_version == "1.0.0"
    assert settings.environment == "production"
    assert settings.debug is True


def test_settings_reject_invalid_environment(monkeypatch):
    monkeypatch.setenv("CAREERPILOT_ENVIRONMENT", "invalid")

    with pytest.raises(ValidationError, match="environment"):
        Settings(_env_file=None)


def test_settings_reject_invalid_debug_value(monkeypatch):
    monkeypatch.setenv("CAREERPILOT_DEBUG", "invalid")

    with pytest.raises(ValidationError, match="debug"):
        Settings(_env_file=None)


def test_settings_load_values_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CAREERPILOT_ENVIRONMENT=test\nCAREERPILOT_DEBUG=true\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.environment == "test"
    assert settings.debug is True


def test_settings_default_log_level_is_info():
    settings = Settings(_env_file=None)

    assert settings.log_level == "INFO"


def test_settings_log_level_can_be_overridden(monkeypatch):
    monkeypatch.setenv("CAREERPILOT_LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=None)

    assert settings.log_level == "DEBUG"


def test_settings_reject_invalid_log_level(monkeypatch):
    monkeypatch.setenv("CAREERPILOT_LOG_LEVEL", "INVALID")

    with pytest.raises(ValidationError, match="log_level"):
        Settings(_env_file=None)


def test_settings_database_url_is_optional_by_default():
    settings = Settings(_env_file=None)

    assert settings.database_url is None


@pytest.mark.parametrize(
    "database_url",
    [
        "postgresql+psycopg://careerpilot:example-only@localhost:5435/careerpilot",
        "postgresql://careerpilot:example-only@example.com/careerpilot?sslmode=require",
    ],
)
def test_settings_loads_and_protects_database_url(monkeypatch, database_url):
    monkeypatch.setenv("CAREERPILOT_DATABASE_URL", database_url)

    settings = Settings(_env_file=None)

    assert settings.database_url is not None
    assert settings.database_url.get_secret_value() == database_url
    assert str(settings.database_url) == "**********"
    assert "example-only" not in repr(settings)
    assert "example-only" not in settings.model_dump_json()


@pytest.mark.parametrize(
    "database_url",
    [
        "sqlite:///careerpilot.db",
        "not-a-valid-database-url",
        "postgresql+asyncpg://careerpilot:example-only@localhost:5435/careerpilot",
        "postgresql://careerpilot:example-only@localhost:5435",
    ],
)
def test_settings_rejects_invalid_database_url(monkeypatch, database_url):
    monkeypatch.setenv("CAREERPILOT_DATABASE_URL", database_url)

    with pytest.raises(ValidationError, match="database_url") as exc_info:
        Settings(_env_file=None)

    assert "example-only" not in str(exc_info.value)


def test_settings_test_database_url_is_optional_by_default():
    settings = Settings(_env_file=None)

    assert settings.test_database_url is None


def test_settings_loads_and_protects_test_database_url(monkeypatch):
    development_url = (
        "postgresql+psycopg://careerpilot:development-placeholder@localhost:5435/careerpilot"
    )

    test_url = "postgresql+psycopg://careerpilot:test-placeholder@localhost:5435/careerpilot_test"

    monkeypatch.setenv("CAREERPILOT_DATABASE_URL", development_url)
    monkeypatch.setenv("CAREERPILOT_TEST_DATABASE_URL", test_url)

    settings = Settings(_env_file=None)

    assert settings.database_url.get_secret_value() == development_url
    assert settings.test_database_url.get_secret_value() == test_url

    assert str(settings.test_database_url) == "**********"
    assert "test-placeholder" not in repr(settings)
    assert "test-placeholder" not in settings.model_dump_json()

    assert settings.database_url != settings.test_database_url


@pytest.mark.parametrize(
    "test_database_url",
    [
        "postgresql+psycopg://careerpilot:example-only@localhost:5435/careerpilot",
        "sqlite:///careerpilot_test.db",
        "postgresql+psycopg://careerpilot:example-only@localhost:5435/",
    ],
)
def test_settings_rejects_invalid_test_database_url(
    monkeypatch,
    test_database_url,
):
    monkeypatch.setenv(
        "CAREERPILOT_TEST_DATABASE_URL",
        test_database_url,
    )

    with pytest.raises(ValidationError, match="test_database_url") as exc_info:
        Settings(_env_file=None)

    assert "example-only" not in str(exc_info.value)
