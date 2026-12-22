import os

import pytest
from alembic.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from alembic import command
from app.core.config import Settings
from app.db.migrations import create_alembic_config
from app.db.session import create_database_engine

USER_REVISION = "0002_create_users"


@pytest.fixture
def postgres_connection():
    if os.getenv("CAREERPILOT_RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip("PostgreSQL integration tests are disabled")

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

                yield connection
            finally:
                transaction.rollback()
    finally:
        engine.dispose()


@pytest.fixture
def migrated_connection(postgres_connection):
    assert not inspect(postgres_connection).has_table("users")

    config = create_alembic_config()
    config.attributes["connection"] = postgres_connection

    command.upgrade(config, USER_REVISION)

    return postgres_connection


@pytest.fixture
def db_session(migrated_connection):
    with Session(
        bind=migrated_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def connected_account_connection(migrated_connection):
    assert not inspect(migrated_connection).has_table("connected_accounts")

    config = create_alembic_config()
    config.attributes["connection"] = migrated_connection

    command.upgrade(config, "0003_create_connected_accounts")

    return migrated_connection


@pytest.fixture
def connected_account_session(connected_account_connection):
    with Session(
        bind=connected_account_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def oauth_credential_connection(connected_account_connection):
    assert not inspect(connected_account_connection).has_table("oauth_credentials")

    config = create_alembic_config()
    config.attributes["connection"] = connected_account_connection

    command.upgrade(config, "0004_create_oauth_credentials")

    return connected_account_connection


@pytest.fixture
def oauth_credential_session(oauth_credential_connection):
    with Session(
        bind=oauth_credential_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def oauth_transaction_connection(oauth_credential_connection):
    connection = oauth_credential_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert not inspect(connection).has_table("oauth_transactions")

    command.upgrade(config, "0005_create_oauth_transactions")

    assert inspect(connection).has_table("oauth_transactions")

    return connection


@pytest.fixture
def oauth_transaction_session(oauth_transaction_connection):
    with Session(
        bind=oauth_transaction_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def login_identity_connection(oauth_transaction_connection):
    connection = oauth_transaction_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert not inspect(connection).has_table("login_identities")

    command.upgrade(config, "0006_create_login_identities")

    assert inspect(connection).has_table("login_identities")

    return connection


@pytest.fixture
def login_identity_session(login_identity_connection):
    with Session(
        bind=login_identity_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def auth_session_connection(login_identity_connection):
    config = create_alembic_config()

    config.attributes["connection"] = login_identity_connection

    command.upgrade(
        config,
        "0007_create_auth_sessions",
    )

    return login_identity_connection


@pytest.fixture
def auth_session_db(auth_session_connection):
    with Session(
        bind=auth_session_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def gmail_email_connection(auth_session_connection):
    connection = auth_session_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert not inspect(connection).has_table("gmail_emails")

    command.upgrade(
        config,
        "0008_create_gmail_emails",
    )

    assert inspect(connection).has_table("gmail_emails")

    return connection


@pytest.fixture
def gmail_email_session(gmail_email_connection):
    with Session(
        bind=gmail_email_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


@pytest.fixture
def gmail_email_classification_connection(
    gmail_email_connection,
):
    config = create_alembic_config()

    config.attributes["connection"] = gmail_email_connection

    command.upgrade(
        config,
        "0009_email_classifications",
    )

    return gmail_email_connection


@pytest.fixture
def gmail_email_classification_session(
    gmail_email_classification_connection,
):
    with Session(
        bind=gmail_email_classification_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session
