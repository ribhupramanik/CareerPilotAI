from base64 import urlsafe_b64decode
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    AnyHttpUrl,
    PostgresDsn,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.encryption import TokenCipher, TokenEncryptionError

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CAREERPILOT_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="forbid",
        hide_input_in_errors=True,
    )

    app_name: str = "CareerPilot AI"
    service_name: str = "careerpilot-api"
    app_version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    database_url: SecretStr | None = None
    test_database_url: SecretStr | None = None
    token_encryption_key: SecretStr | None = None
    email_encryption_key: SecretStr | None = None
    google_client_id: str | None = None
    google_client_secret: SecretStr | None = None
    google_redirect_uri: str | None = None

    @field_validator("database_url", "test_database_url")
    @classmethod
    def validate_database_url(
        cls,
        value: SecretStr | None,
        info: ValidationInfo,
    ) -> SecretStr | None:
        if value is None:
            return None

        try:
            dsn = PostgresDsn(value.get_secret_value())
        except ValidationError:
            raise ValueError("A valid PostgreSQL database URL is required") from None

        if dsn.scheme not in {"postgresql", "postgresql+psycopg"}:
            raise ValueError("Unsupported PostgreSQL driver")

        if dsn.path in (None, "", "/"):
            raise ValueError("Database name is required")

        if info.field_name == "test_database_url" and dsn.path != "/careerpilot_test":
            raise ValueError("Test database must be careerpilot_test")

        return value

    @field_validator("token_encryption_key")
    @classmethod
    def validate_token_encryption_key(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:
        if value is None or not value.get_secret_value():
            return None

        TokenCipher(value)

        return value

    @field_validator(
        "google_client_id",
        "google_redirect_uri",
    )
    @classmethod
    def normalize_google_configuration(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        return value.strip() or None

    @field_validator("google_client_secret")
    @classmethod
    def normalize_google_client_secret(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:
        if value is None or not value.get_secret_value().strip():
            return None

        return value

    @model_validator(mode="after")
    def validate_google_oauth_configuration(self) -> Self:
        configuration = (
            self.google_client_id,
            self.google_client_secret,
            self.google_redirect_uri,
        )

        if not any(configuration):
            return self

        if (
            self.google_client_id is None
            or self.google_client_secret is None
            or self.google_redirect_uri is None
        ):
            raise ValueError("Google OAuth requires client ID, client secret and redirect URI")

        if self.token_encryption_key is None:
            raise ValueError("Google OAuth requires a token encryption key")

        try:
            redirect_uri = AnyHttpUrl(self.google_redirect_uri)
        except ValidationError:
            raise ValueError("Invalid Google OAuth redirect URI") from None

        if any(
            (
                redirect_uri.username is not None,
                redirect_uri.password is not None,
                redirect_uri.query is not None,
                redirect_uri.fragment is not None,
                redirect_uri.path != "/auth/google/callback",
            )
        ):
            raise ValueError("Invalid Google OAuth redirect URI")

        if redirect_uri.scheme != "https":
            if self.environment == "production" or redirect_uri.host not in {
                "localhost",
                "127.0.0.1",
            }:
                raise ValueError("Invalid Google OAuth redirect URI")

        return self

    @property
    def google_oauth_enabled(self) -> bool:
        return self.google_client_id is not None

    @field_validator("email_encryption_key")
    @classmethod
    def validate_email_encryption_key(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:
        if value is None or not value.get_secret_value():
            return None

        try:
            TokenCipher(value)
        except TokenEncryptionError:
            raise ValueError("Invalid email encryption key") from None

        return value

    @model_validator(mode="after")
    def validate_separate_encryption_keys(self) -> Self:
        if self.token_encryption_key is not None and self.email_encryption_key is not None:
            token_key = urlsafe_b64decode(self.token_encryption_key.get_secret_value())

            email_key = urlsafe_b64decode(self.email_encryption_key.get_secret_value())

            if token_key == email_key:
                raise ValueError("Email encryption key must differ from token encryption key")

        return self
