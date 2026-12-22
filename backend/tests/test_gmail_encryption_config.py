import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError

from app.core.config import Settings


@pytest.fixture(autouse=True)
def isolate_encryption_environment(monkeypatch):
    monkeypatch.delenv(
        "CAREERPILOT_EMAIL_ENCRYPTION_KEY",
        raising=False,
    )

    monkeypatch.delenv(
        "CAREERPILOT_TOKEN_ENCRYPTION_KEY",
        raising=False,
    )


@pytest.mark.parametrize(
    "value",
    [None, "", SecretStr("")],
)
def test_email_encryption_key_is_optional(value):
    settings = Settings(
        _env_file=None,
        email_encryption_key=value,
    )

    assert settings.email_encryption_key is None


def test_email_encryption_key_loads_securely_from_environment(
    monkeypatch,
):
    key = Fernet.generate_key().decode("ascii")

    monkeypatch.setenv(
        "CAREERPILOT_EMAIL_ENCRYPTION_KEY",
        key,
    )

    settings = Settings(_env_file=None)

    assert isinstance(
        settings.email_encryption_key,
        SecretStr,
    )

    assert settings.email_encryption_key.get_secret_value() == key

    assert key not in repr(settings)
    assert key not in str(settings)
    assert key not in settings.model_dump_json()


def test_email_encryption_key_loads_from_env_file(tmp_path):
    key = Fernet.generate_key().decode("ascii")

    env_file = tmp_path / ".env"

    env_file.write_text(
        f"CAREERPILOT_EMAIL_ENCRYPTION_KEY={key}\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.email_encryption_key.get_secret_value() == key


def test_settings_rejects_invalid_email_encryption_key():
    invalid_key = "invalid-synthetic-email-key"

    with pytest.raises(ValidationError) as error:
        Settings(
            _env_file=None,
            email_encryption_key=invalid_key,
        )

    assert "Invalid email encryption key" in str(error.value)
    assert invalid_key not in str(error.value)


def test_settings_accepts_distinct_encryption_keys():
    token_key = SecretStr(Fernet.generate_key().decode("ascii"))

    email_key = SecretStr(Fernet.generate_key().decode("ascii"))

    settings = Settings(
        _env_file=None,
        token_encryption_key=token_key,
        email_encryption_key=email_key,
    )

    assert settings.token_encryption_key == token_key
    assert settings.email_encryption_key == email_key


@pytest.mark.parametrize(
    "additional_padding",
    ["", "="],
)
def test_settings_rejects_shared_encryption_key_material(
    additional_padding,
):
    key = Fernet.generate_key().decode("ascii")

    with pytest.raises(ValidationError) as error:
        Settings(
            _env_file=None,
            token_encryption_key=SecretStr(key),
            email_encryption_key=SecretStr(key + additional_padding),
        )

    message = str(error.value)

    if additional_padding:
        assert (
            "Email encryption key must differ" in message
            or "Invalid email encryption key" in message
        )
    else:
        assert "Email encryption key must differ" in message
    assert key not in str(error.value)
