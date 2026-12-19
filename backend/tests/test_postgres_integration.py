import os

import pytest
from sqlalchemy import text

from app.core.config import Settings
from app.db.health import check_database_connection
from app.db.session import create_database_engine


@pytest.mark.skipif(
    os.getenv("CAREERPILOT_RUN_POSTGRES_INTEGRATION") != "1",
    reason="PostgreSQL integration tests are disabled",
)
def test_local_postgres_database_connectivity():
    settings = Settings()

    assert settings.environment == "development"

    engine = create_database_engine(settings)

    try:
        assert engine.url.host in {"localhost", "127.0.0.1"}
        assert engine.url.port == 5435
        assert engine.url.database == "careerpilot"

        assert check_database_connection(engine) is True

        with engine.connect() as connection:
            database_name = connection.execute(text("SELECT current_database()")).scalar_one()

        assert database_name == "careerpilot"
    finally:
        engine.dispose()
