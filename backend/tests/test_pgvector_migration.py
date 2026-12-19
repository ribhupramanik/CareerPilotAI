import os
from io import StringIO

import pytest
from alembic.migration import MigrationContext
from sqlalchemy import Connection, text

from alembic import command
from app.core.config import Settings
from app.db.migrations import create_alembic_config
from app.db.session import create_database_engine

REVISION_ID = "0001_enable_pgvector"


def is_vector_extension_installed(connection: Connection) -> bool:
    result = connection.execute(
        text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
    ).scalar_one()

    return bool(result)


@pytest.mark.parametrize(
    ("migration_command", "revision", "expected_statement"),
    [
        (
            command.upgrade,
            REVISION_ID,
            "CREATE EXTENSION IF NOT EXISTS vector",
        ),
        (
            command.downgrade,
            f"{REVISION_ID}:base",
            "DROP EXTENSION IF EXISTS vector",
        ),
    ],
    ids=["upgrade", "downgrade"],
)
def test_pgvector_migration_generates_expected_offline_sql(
    migration_command,
    revision,
    expected_statement,
):
    output = StringIO()

    config = create_alembic_config()
    config.output_buffer = output

    migration_command(config, revision, sql=True)

    assert expected_statement in output.getvalue()


@pytest.mark.skipif(
    os.getenv("CAREERPILOT_RUN_POSTGRES_INTEGRATION") != "1",
    reason="PostgreSQL integration tests are disabled",
)
def test_pgvector_migration_upgrade_and_downgrade():
    settings = Settings()

    assert settings.test_database_url is not None

    test_settings = Settings(
        _env_file=None,
        environment="test",
        database_url=settings.test_database_url,
    )

    engine = create_database_engine(test_settings)

    try:
        assert engine.url.host in {"localhost", "127.0.0.1"}
        assert engine.url.port == 5435
        assert engine.url.database == "careerpilot_test"

        with engine.connect() as connection:
            transaction = connection.begin()

            try:
                database_name = connection.execute(text("SELECT current_database()")).scalar_one()

                assert database_name == "careerpilot_test"

                assert MigrationContext.configure(connection).get_current_revision() is None

                assert is_vector_extension_installed(connection) is False

                config = create_alembic_config()
                config.attributes["connection"] = connection

                command.upgrade(config, REVISION_ID)

                assert is_vector_extension_installed(connection) is True

                assert MigrationContext.configure(connection).get_current_revision() == REVISION_ID

                distance = connection.execute(
                    text("SELECT '[1,2,3]'::vector <-> '[1,2,3]'::vector")
                ).scalar_one()

                assert distance == 0.0

                command.downgrade(config, "base")

                assert is_vector_extension_installed(connection) is False

                assert MigrationContext.configure(connection).get_current_revision() is None

                assert transaction.is_active
            finally:
                transaction.rollback()
    finally:
        engine.dispose()
