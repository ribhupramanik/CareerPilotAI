import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.core.encryption import (
    TokenCipher,
    TokenEncryptionError,
    create_token_cipher,
)


def test_encryption_key_is_optional_by_default(monkeypatch):
    monkeypatch.delenv(
        "CAREERPILOT_TOKEN_ENCRYPTION_KEY",
        raising=False,
    )

    settings = Settings(_env_file=None)

    assert settings.token_encryption_key is None


def test_encryption_key_is_loaded_securely_from_environment(
    monkeypatch,
):
    key = Fernet.generate_key().decode("ascii")

    monkeypatch.setenv(
        "CAREERPILOT_TOKEN_ENCRYPTION_KEY",
        key,
    )

    settings = Settings(_env_file=None)

    assert isinstance(
        settings.token_encryption_key,
        SecretStr,
    )

    assert settings.token_encryption_key.get_secret_value() == key

    assert key not in str(settings)
    assert key not in repr(settings)
    assert key not in settings.model_dump_json()


def test_encryption_key_can_be_loaded_from_env_file(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv(
        "CAREERPILOT_TOKEN_ENCRYPTION_KEY",
        raising=False,
    )

    key = Fernet.generate_key().decode("ascii")

    env_file = tmp_path / ".env"

    env_file.write_text(
        f"CAREERPILOT_TOKEN_ENCRYPTION_KEY={key}\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.token_encryption_key is not None

    assert settings.token_encryption_key.get_secret_value() == key


@pytest.mark.parametrize(
    "invalid_key",
    [
        "example-invalid-secret-key",
        "malformed-key-123",
        "invalid-key-特殊文字",
    ],
)
def test_settings_rejects_invalid_encryption_key(
    invalid_key,
):
    with pytest.raises(ValidationError) as exc:
        Settings(
            _env_file=None,
            token_encryption_key=invalid_key,
        )

    assert "Invalid token encryption key" in str(exc.value)
    assert invalid_key not in str(exc.value)


@pytest.mark.parametrize(
    "empty_key",
    [
        "",
        SecretStr(""),
    ],
)
def test_settings_treats_empty_encryption_key_as_unconfigured(
    empty_key,
):
    settings = Settings(
        _env_file=None,
        token_encryption_key=empty_key,
    )

    assert settings.token_encryption_key is None


def test_token_cipher_can_be_created_from_settings():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    settings = Settings(
        _env_file=None,
        token_encryption_key=key,
    )

    cipher = create_token_cipher(settings.token_encryption_key)

    assert isinstance(cipher, TokenCipher)

    token = SecretStr("example-oauth-token")

    ciphertext = cipher.encrypt(token)
    decrypted = cipher.decrypt(ciphertext)

    assert decrypted.get_secret_value() == token.get_secret_value()


def test_token_cipher_requires_configured_encryption_key():
    settings = Settings(
        _env_file=None,
        token_encryption_key=None,
    )

    with pytest.raises(TokenEncryptionError) as exc:
        create_token_cipher(settings.token_encryption_key)

    assert str(exc.value) == ("Token encryption key is not configured")
