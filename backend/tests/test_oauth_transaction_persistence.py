from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from app.db.migrations import create_alembic_config
from app.models.oauth_transaction import OAuthTransaction
from app.models.user import User

REVISION = "0005_create_oauth_transactions"
PREVIOUS_REVISION = "0004_create_oauth_credentials"


@pytest.fixture
def oauth_transaction_connection(oauth_credential_connection):
    connection = oauth_credential_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert not inspect(connection).has_table("oauth_transactions")

    command.upgrade(config, REVISION)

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
def transaction_owner(oauth_transaction_session):
    user = User(
        email=f"{uuid4()}@example.com",
        display_name="Test User",
    )

    oauth_transaction_session.add(user)
    oauth_transaction_session.flush()

    return user


def build_transaction(**overrides):
    values = {
        "state_digest": "a" * 64,
        "browser_session_digest": "b" * 64,
        "nonce_digest": "c" * 64,
        "encrypted_code_verifier": "sample-encrypted-verifier",
        "purpose": "sign_in",
        "initiating_user_id": None,
        "expires_at": datetime.now(UTC) + timedelta(minutes=10),
    }

    values.update(overrides)

    return OAuthTransaction(**values)


def test_oauth_sign_in_transaction_can_be_persisted_and_retrieved(
    oauth_transaction_session,
):
    session = oauth_transaction_session
    transaction = build_transaction()

    session.add(transaction)
    session.flush()

    state_digest = transaction.state_digest
    expiry = transaction.expires_at

    session.expunge_all()

    stored = session.get(OAuthTransaction, state_digest)

    assert stored is not None
    assert stored.state_digest == "a" * 64
    assert stored.browser_session_digest == "b" * 64
    assert stored.nonce_digest == "c" * 64
    assert stored.encrypted_code_verifier == "sample-encrypted-verifier"
    assert stored.purpose == "sign_in"
    assert stored.initiating_user_id is None
    assert stored.expires_at == expiry
    assert stored.created_at is not None
    assert stored.created_at.tzinfo is not None


@pytest.mark.parametrize(
    "purpose",
    [
        "gmail_read",
        "gmail_send",
        "calendar_events",
    ],
)
def test_authenticated_integration_transaction_can_be_persisted(
    oauth_transaction_session,
    transaction_owner,
    purpose,
):
    session = oauth_transaction_session
    owner_id = transaction_owner.id

    transaction = build_transaction(
        purpose=purpose,
        initiating_user_id=owner_id,
    )

    session.add(transaction)
    session.flush()
    session.expunge_all()

    stored = session.get(OAuthTransaction, "a" * 64)

    assert stored is not None
    assert stored.purpose == purpose
    assert stored.initiating_user_id == owner_id


def test_database_rejects_duplicate_oauth_state_digest(
    oauth_transaction_session,
):
    session = oauth_transaction_session

    session.add(build_transaction())
    session.flush()
    session.expunge_all()

    session.add(
        build_transaction(
            browser_session_digest="d" * 64,
            nonce_digest="e" * 64,
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == "pk_oauth_transactions"

    session.rollback()


def test_database_rejects_unsupported_authorization_purpose(
    oauth_transaction_session,
    transaction_owner,
):
    session = oauth_transaction_session

    session.add(
        build_transaction(
            purpose="unsupported",
            initiating_user_id=transaction_owner.id,
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == ("ck_oauth_transactions_purpose_supported")

    session.rollback()


def test_database_rejects_sign_in_transaction_with_user_binding(
    oauth_transaction_session,
    transaction_owner,
):
    session = oauth_transaction_session

    session.add(
        build_transaction(
            initiating_user_id=transaction_owner.id,
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == ("ck_oauth_transactions_purpose_user_binding")

    session.rollback()


@pytest.mark.parametrize(
    "purpose",
    [
        "gmail_read",
        "gmail_send",
        "calendar_events",
    ],
)
def test_database_rejects_integration_transaction_without_user_binding(
    oauth_transaction_session,
    purpose,
):
    session = oauth_transaction_session

    session.add(build_transaction(purpose=purpose))

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == ("ck_oauth_transactions_purpose_user_binding")

    session.rollback()


@pytest.mark.parametrize(
    "field",
    [
        "state_digest",
        "browser_session_digest",
        "nonce_digest",
    ],
)
def test_database_rejects_invalid_digest_length(
    oauth_transaction_session,
    field,
):
    session = oauth_transaction_session

    session.add(build_transaction(**{field: "invalid-digest"}))

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == ("ck_oauth_transactions_digest_length")

    session.rollback()


def test_database_rejects_empty_encrypted_code_verifier(
    oauth_transaction_session,
):
    session = oauth_transaction_session

    session.add(
        build_transaction(
            encrypted_code_verifier="",
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == ("ck_oauth_transactions_verifier_not_empty")

    session.rollback()


def test_database_rejects_transaction_for_nonexistent_user(
    oauth_transaction_session,
):
    session = oauth_transaction_session

    session.add(
        build_transaction(
            purpose="gmail_read",
            initiating_user_id=uuid4(),
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == (
        "fk_oauth_transactions_initiating_user_id_users"
    )

    session.rollback()


def test_deleting_user_removes_only_their_oauth_transactions(
    oauth_transaction_session,
    transaction_owner,
):
    session = oauth_transaction_session

    another_user = User(
        email=f"{uuid4()}@example.com",
    )

    session.add(another_user)
    session.flush()

    owned_transaction = build_transaction(
        purpose="gmail_read",
        initiating_user_id=transaction_owner.id,
    )

    another_transaction = build_transaction(
        state_digest="d" * 64,
        purpose="calendar_events",
        initiating_user_id=another_user.id,
    )

    sign_in_transaction = build_transaction(
        state_digest="e" * 64,
    )

    session.add_all(
        [
            owned_transaction,
            another_transaction,
            sign_in_transaction,
        ]
    )
    session.flush()

    session.delete(transaction_owner)
    session.flush()
    session.expunge_all()

    assert session.get(OAuthTransaction, "a" * 64) is None
    assert session.get(OAuthTransaction, "d" * 64) is not None
    assert session.get(OAuthTransaction, "e" * 64) is not None


def test_oauth_transaction_migration_can_be_downgraded(
    oauth_transaction_connection,
):
    connection = oauth_transaction_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert MigrationContext.configure(connection).get_current_revision() == REVISION

    command.downgrade(config, PREVIOUS_REVISION)

    inspector = inspect(connection)

    assert not inspector.has_table("oauth_transactions")
    assert inspector.has_table("users")
    assert inspector.has_table("connected_accounts")
    assert inspector.has_table("oauth_credentials")

    assert MigrationContext.configure(connection).get_current_revision() == PREVIOUS_REVISION
