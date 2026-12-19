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
