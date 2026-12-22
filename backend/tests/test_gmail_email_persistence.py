from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from alembic.migration import MigrationContext
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.core.encryption import TokenCipher
from app.db.migrations import create_alembic_config
from app.models import ConnectedAccount, GmailEmail, User

CURRENT_REVISION = "0008_create_gmail_emails"
PREVIOUS_REVISION = "0007_create_auth_sessions"

RECEIVED_AT = datetime(
    2026,
    12,
    21,
    10,
    30,
    tzinfo=UTC,
)

SYNTHETIC_CONTENT = (
    '{"subject":"Application received","body_text":"Synthetic application confirmation"}'
)


@pytest.fixture
def content_cipher():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    return TokenCipher(key)


def create_account(session, subject, user=None):
    if user is None:
        user = User(
            email=f"{subject}@example.com",
        )

        session.add(user)
        session.flush()

    account = ConnectedAccount(
        user_id=user.id,
        provider="google",
        provider_subject=subject,
        email=f"{subject}@example.com",
    )

    session.add(account)
    session.flush()

    return account


@pytest.fixture
def connected_account(gmail_email_session):
    return create_account(
        gmail_email_session,
        "gmail-test-account",
    )


@pytest.fixture
def email_values(connected_account, content_cipher):
    return {
        "connected_account_id": connected_account.id,
        "gmail_message_id": "message-123",
        "gmail_thread_id": "thread-123",
        "received_at": RECEIVED_AT,
        "encrypted_content": content_cipher.encrypt(SecretStr(SYNTHETIC_CONTENT)),
    }


def test_gmail_email_can_be_persisted_and_retrieved(
    gmail_email_session,
    email_values,
    content_cipher,
):
    email = GmailEmail(**email_values)

    gmail_email_session.add(email)
    gmail_email_session.commit()

    email_id = email.id

    gmail_email_session.expunge_all()

    stored = gmail_email_session.get(
        GmailEmail,
        email_id,
    )

    assert stored is not None
    assert isinstance(stored.id, UUID)
    assert stored.id.version == 4

    assert stored.connected_account_id == (email_values["connected_account_id"])

    assert stored.gmail_message_id == "message-123"
    assert stored.gmail_thread_id == "thread-123"
    assert stored.received_at == RECEIVED_AT

    assert stored.created_at.utcoffset() is not None
    assert stored.updated_at.utcoffset() is not None

    raw_content = gmail_email_session.execute(
        text("SELECT encrypted_content FROM gmail_emails WHERE id = :email_id"),
        {"email_id": email_id},
    ).scalar_one()

    assert raw_content != SYNTHETIC_CONTENT

    assert content_cipher.decrypt(raw_content).get_secret_value() == SYNTHETIC_CONTENT


def test_database_rejects_duplicate_email_within_account(
    gmail_email_session,
    email_values,
):
    gmail_email_session.add(GmailEmail(**email_values))

    gmail_email_session.flush()

    gmail_email_session.add(GmailEmail(**email_values))

    with pytest.raises(IntegrityError) as error:
        gmail_email_session.flush()

    assert error.value.orig.sqlstate == "23505"

    assert error.value.orig.diag.constraint_name == ("uq_gmail_emails_account_message")

    gmail_email_session.rollback()


@pytest.mark.parametrize("same_user", [True, False])
def test_distinct_accounts_can_store_same_message_identifier(
    gmail_email_session,
    connected_account,
    email_values,
    same_user,
):
    owner = (
        gmail_email_session.get(
            User,
            connected_account.user_id,
        )
        if same_user
        else None
    )

    another_account = create_account(
        gmail_email_session,
        "second-gmail-account",
        user=owner,
    )

    first = GmailEmail(**email_values)

    second = GmailEmail(
        **(
            email_values
            | {
                "connected_account_id": another_account.id,
            }
        )
    )

    gmail_email_session.add_all([first, second])
    gmail_email_session.flush()

    assert first.id != second.id

    assert first.gmail_message_id == second.gmail_message_id

    assert first.connected_account_id != (second.connected_account_id)


def test_account_can_store_multiple_messages_in_same_thread(
    gmail_email_session,
    email_values,
):
    first = GmailEmail(**email_values)

    second = GmailEmail(
        **(
            email_values
            | {
                "gmail_message_id": "message-456",
            }
        )
    )

    gmail_email_session.add_all([first, second])
    gmail_email_session.flush()

    messages = gmail_email_session.scalars(
        select(GmailEmail).where(
            GmailEmail.connected_account_id == email_values["connected_account_id"],
            GmailEmail.gmail_thread_id == "thread-123",
        )
    ).all()

    assert len(messages) == 2

    assert {message.gmail_message_id for message in messages} == {
        "message-123",
        "message-456",
    }


def test_database_rejects_email_for_nonexistent_account(
    gmail_email_session,
    email_values,
):
    gmail_email_session.add(
        GmailEmail(
            **(
                email_values
                | {
                    "connected_account_id": uuid4(),
                }
            )
        )
    )

    with pytest.raises(IntegrityError) as error:
        gmail_email_session.flush()

    assert error.value.orig.sqlstate == "23503"

    gmail_email_session.rollback()


@pytest.mark.parametrize(
    ("field", "constraint_name"),
    [
        (
            "gmail_message_id",
            "ck_gmail_emails_message_id_not_empty",
        ),
        (
            "gmail_thread_id",
            "ck_gmail_emails_thread_id_not_empty",
        ),
        (
            "encrypted_content",
            "ck_gmail_emails_encrypted_content_not_empty",
        ),
    ],
)
def test_database_rejects_empty_email_values(
    gmail_email_session,
    email_values,
    field,
    constraint_name,
):
    gmail_email_session.add(
        GmailEmail(
            **(
                email_values
                | {
                    field: "",
                }
            )
        )
    )

    with pytest.raises(IntegrityError) as error:
        gmail_email_session.flush()

    assert error.value.orig.sqlstate == "23514"

    assert error.value.orig.diag.constraint_name == (constraint_name)

    gmail_email_session.rollback()


@pytest.mark.parametrize(
    "field",
    [
        "connected_account_id",
        "gmail_message_id",
        "gmail_thread_id",
        "received_at",
        "encrypted_content",
    ],
)
def test_database_rejects_missing_required_email_values(
    gmail_email_session,
    email_values,
    field,
):
    gmail_email_session.add(
        GmailEmail(
            **(
                email_values
                | {
                    field: None,
                }
            )
        )
    )

    with pytest.raises(IntegrityError) as error:
        gmail_email_session.flush()

    assert error.value.orig.sqlstate == "23502"

    assert error.value.orig.diag.column_name == field

    gmail_email_session.rollback()


def test_email_content_update_refreshes_timestamp(
    gmail_email_session,
    email_values,
    content_cipher,
):
    previous_timestamp = datetime(
        2000,
        1,
        1,
        tzinfo=UTC,
    )

    email = GmailEmail(
        **email_values,
        updated_at=previous_timestamp,
    )

    gmail_email_session.add(email)
    gmail_email_session.flush()
    gmail_email_session.refresh(email)

    original_created_at = email.created_at

    email.encrypted_content = content_cipher.encrypt(SecretStr("Updated synthetic email content"))

    gmail_email_session.flush()
    gmail_email_session.refresh(email)

    assert email.updated_at > previous_timestamp
    assert email.created_at == original_created_at
    assert email.received_at == RECEIVED_AT


def test_deleting_account_removes_only_its_emails(
    gmail_email_session,
    connected_account,
    email_values,
):
    owner = gmail_email_session.get(
        User,
        connected_account.user_id,
    )

    another_account = create_account(
        gmail_email_session,
        "another-gmail-account",
        user=owner,
    )

    first = GmailEmail(**email_values)

    second = GmailEmail(
        **(
            email_values
            | {
                "connected_account_id": another_account.id,
            }
        )
    )

    gmail_email_session.add_all([first, second])
    gmail_email_session.flush()

    first_id = first.id
    second_id = second.id
    owner_id = owner.id

    gmail_email_session.delete(connected_account)
    gmail_email_session.flush()
    gmail_email_session.expunge_all()

    assert (
        gmail_email_session.get(
            GmailEmail,
            first_id,
        )
        is None
    )

    assert (
        gmail_email_session.get(
            GmailEmail,
            second_id,
        )
        is not None
    )

    assert (
        gmail_email_session.get(
            User,
            owner_id,
        )
        is not None
    )


def test_deleting_user_removes_only_their_emails(
    gmail_email_session,
    connected_account,
    email_values,
):
    another_account = create_account(
        gmail_email_session,
        "different-user-account",
    )

    first = GmailEmail(**email_values)

    second = GmailEmail(
        **(
            email_values
            | {
                "connected_account_id": another_account.id,
            }
        )
    )

    gmail_email_session.add_all([first, second])
    gmail_email_session.flush()

    first_id = first.id
    second_id = second.id

    owner = gmail_email_session.get(
        User,
        connected_account.user_id,
    )

    gmail_email_session.delete(owner)
    gmail_email_session.flush()
    gmail_email_session.expunge_all()

    assert (
        gmail_email_session.get(
            GmailEmail,
            first_id,
        )
        is None
    )

    assert (
        gmail_email_session.get(
            GmailEmail,
            second_id,
        )
        is not None
    )


def test_database_creates_required_email_indexes(
    gmail_email_connection,
):
    inspector = inspect(gmail_email_connection)

    indexes = {
        index["name"]: index["column_names"] for index in inspector.get_indexes("gmail_emails")
    }

    assert indexes["ix_gmail_emails_account_received_at"] == [
        "connected_account_id",
        "received_at",
    ]

    assert indexes["ix_gmail_emails_account_thread"] == [
        "connected_account_id",
        "gmail_thread_id",
    ]


def test_gmail_email_migration_can_be_downgraded_and_upgraded(
    gmail_email_connection,
):
    connection = gmail_email_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert inspect(connection).has_table("gmail_emails")

    command.downgrade(
        config,
        PREVIOUS_REVISION,
    )

    inspector = inspect(connection)

    assert not inspector.has_table("gmail_emails")
    assert inspector.has_table("users")
    assert inspector.has_table("connected_accounts")
    assert inspector.has_table("auth_sessions")
    assert inspector.has_table("oauth_credentials")

    assert MigrationContext.configure(connection).get_current_revision() == PREVIOUS_REVISION

    command.upgrade(
        config,
        CURRENT_REVISION,
    )

    assert inspect(connection).has_table("gmail_emails")

    assert MigrationContext.configure(connection).get_current_revision() == CURRENT_REVISION
