from pathlib import Path
from typing import Literal

from pydantic import PostgresDsn, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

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

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr | None) -> SecretStr | None:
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

        return value
