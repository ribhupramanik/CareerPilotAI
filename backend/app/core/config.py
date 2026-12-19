from pathlib import Path
from typing import Literal

from pydantic import PostgresDsn, SecretStr, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.encryption import TokenCipher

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
