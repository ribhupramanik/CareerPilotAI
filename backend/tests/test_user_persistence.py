import os
from datetime import UTC, datetime
from uuid import UUID

import pytest
from alembic.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from app.core.config import Settings
from app.db.migrations import create_alembic_config
from app.db.session import create_database_engine
from app.models import User

USER_REVISION = "0002_create_users"
PREVIOUS_REVISION = "0001_enable_pgvector"

pytestmark = pytest.mark.skipif(
    os.getenv("CAREERPILOT_RUN_POSTGRES_INTEGRATION") != "1",
    reason="PostgreSQL integration tests are disabled",
)


@pytest.fixture
def migrated_connection():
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
                assert not inspect(connection).has_table("users")

                config = create_alembic_config()
                config.attributes["connection"] = connection

                command.upgrade(config, USER_REVISION)

                yield connection
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


@pytest.fixture
def db_session(migrated_connection):
    with Session(
        bind=migrated_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


def test_user_can_be_persisted_and_retrieved(db_session):
    user = User(
        email="candidate@example.com",
        display_name="Demo Candidate",
    )

    db_session.add(user)
    db_session.commit()

    user_id = user.id

    db_session.expunge_all()

    stored_user = db_session.get(User, user_id)

    assert stored_user is not None
    assert isinstance(stored_user.id, UUID)
    assert stored_user.id.version == 4
    assert stored_user.email == "candidate@example.com"
    assert stored_user.display_name == "Demo Candidate"
    assert stored_user.created_at.utcoffset() is not None
    assert stored_user.updated_at.utcoffset() is not None


def test_user_can_be_created_without_display_name(db_session):
    user = User(email="anonymous@example.com")

    db_session.add(user)
    db_session.flush()
    db_session.refresh(user)

    assert user.display_name is None


def test_database_rejects_duplicate_user_email(db_session):
    db_session.add(User(email="duplicate@example.com"))
    db_session.flush()

    db_session.add(User(email="duplicate@example.com"))

    with pytest.raises(IntegrityError) as exc:
        db_session.flush()

    assert exc.value.orig.sqlstate == "23505"

    db_session.rollback()


def test_database_rejects_user_without_email(db_session):
    db_session.add(User())

    with pytest.raises(IntegrityError) as exc:
        db_session.flush()

    assert exc.value.orig.sqlstate == "23502"

    db_session.rollback()


def test_user_update_refreshes_updated_at_timestamp(db_session):
    previous_timestamp = datetime(2000, 1, 1, tzinfo=UTC)

    user = User(
        email="update@example.com",
        display_name="Original Name",
        updated_at=previous_timestamp,
    )

    db_session.add(user)
    db_session.flush()
    db_session.refresh(user)

    original_created_at = user.created_at

    user.display_name = "Updated Name"

    db_session.flush()
    db_session.refresh(user)

    assert user.display_name == "Updated Name"
    assert user.updated_at > previous_timestamp
    assert user.created_at == original_created_at


def test_user_migration_can_be_downgraded(migrated_connection):
    assert inspect(migrated_connection).has_table("users")

    config = create_alembic_config()
    config.attributes["connection"] = migrated_connection

    command.downgrade(config, PREVIOUS_REVISION)

    assert not inspect(migrated_connection).has_table("users")

    assert (
        MigrationContext.configure(migrated_connection).get_current_revision() == PREVIOUS_REVISION
    )

    vector_installed = migrated_connection.execute(
        text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
    ).scalar_one()

    assert vector_installed is True
