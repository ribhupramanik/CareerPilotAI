from io import StringIO
from pathlib import Path

from alembic.script import ScriptDirectory
from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

from alembic import command
from app.core.config import BACKEND_DIR
from app.db.base import Base
from app.db.migrations import create_alembic_config


def test_declarative_base_uses_shared_metadata():
    assert issubclass(Base, DeclarativeBase)
    assert isinstance(Base.metadata, MetaData)

    assert {
        "ix",
        "uq",
        "ck",
        "fk",
        "pk",
    }.issubset(Base.metadata.naming_convention)


def test_alembic_configuration_is_independent_of_working_directory(
    monkeypatch,
    tmp_path,
):
    monkeypatch.chdir(tmp_path)

    config = create_alembic_config()
    script_directory = ScriptDirectory.from_config(config)

    assert Path(script_directory.dir).resolve() == (BACKEND_DIR / "alembic").resolve()

    assert config.get_main_option("sqlalchemy.url") is None


def test_alembic_supports_offline_migrations_without_credentials(
    monkeypatch,
):
    monkeypatch.setenv(
        "CAREERPILOT_DATABASE_URL",
        "invalid-database-url",
    )

    output = StringIO()

    config = create_alembic_config()
    config.output_buffer = output

    command.upgrade(config, "head", sql=True)

    generated_sql = output.getvalue()

    assert "BEGIN;" in generated_sql
    assert "COMMIT;" in generated_sql
