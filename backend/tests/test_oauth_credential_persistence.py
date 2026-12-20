from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from alembic.migration import MigrationContext
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.core.encryption import TokenCipher
from app.db.migrations import create_alembic_config
from app.models import ConnectedAccount, OAuthCredential, User

PREVIOUS_REVISION = "0003_create_connected_accounts"

ACCESS_TOKEN = "synthetic-access-token"
REFRESH_TOKEN = "synthetic-refresh-token"


@pytest.fixture
def token_cipher():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    return TokenCipher(key)


@pytest.fixture
def connected_account(oauth_credential_session):
    user = User(email="candidate@example.com")

    oauth_credential_session.add(user)
    oauth_credential_session.flush()

    account = ConnectedAccount(
        user_id=user.id,
        provider="google",
        provider_subject="credential-account",
        email="candidate@example.com",
    )

    oauth_credential_session.add(account)
    oauth_credential_session.flush()

    return account


@pytest.fixture
def credential_values(connected_account, token_cipher):
    return {
        "connected_account_id": connected_account.id,
        "encrypted_access_token": token_cipher.encrypt(SecretStr(ACCESS_TOKEN)),
        "encrypted_refresh_token": token_cipher.encrypt(SecretStr(REFRESH_TOKEN)),
        "expires_at": datetime(2030, 1, 1, tzinfo=UTC),
        "refresh_token_expires_at": datetime(2030, 2, 1, tzinfo=UTC),
        "granted_scopes": [
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/calendar.events",
        ],
    }


def test_oauth_credential_can_be_persisted_and_retrieved(
    oauth_credential_session,
    credential_values,
    token_cipher,
):
    credential = OAuthCredential(**credential_values)

    oauth_credential_session.add(credential)
    oauth_credential_session.commit()

    credential_id = credential.id

    oauth_credential_session.expunge_all()

    stored = oauth_credential_session.get(
        OAuthCredential,
        credential_id,
    )

    assert stored is not None
    assert isinstance(stored.id, UUID)
    assert stored.id.version == 4

    assert stored.connected_account_id == (credential_values["connected_account_id"])

    assert stored.granted_scopes == (credential_values["granted_scopes"])

    assert stored.expires_at == credential_values["expires_at"]

    assert stored.refresh_token_expires_at == (credential_values["refresh_token_expires_at"])

    assert stored.created_at.utcoffset() is not None
    assert stored.updated_at.utcoffset() is not None

    raw_tokens = oauth_credential_session.execute(
        text(
            "SELECT encrypted_access_token, "
            "encrypted_refresh_token "
            "FROM oauth_credentials "
            "WHERE id = :credential_id"
        ),
        {"credential_id": credential_id},
    ).one()

    assert raw_tokens.encrypted_access_token != ACCESS_TOKEN
    assert raw_tokens.encrypted_refresh_token != REFRESH_TOKEN

    assert (
        token_cipher.decrypt(raw_tokens.encrypted_access_token).get_secret_value() == ACCESS_TOKEN
    )

    assert (
        token_cipher.decrypt(raw_tokens.encrypted_refresh_token).get_secret_value() == REFRESH_TOKEN
    )


def test_oauth_credential_allows_missing_refresh_token(
    oauth_credential_session,
    credential_values,
):
    credential = OAuthCredential(
        **(
            credential_values
            | {
                "encrypted_refresh_token": None,
                "refresh_token_expires_at": None,
            }
        )
    )

    oauth_credential_session.add(credential)
    oauth_credential_session.flush()
    oauth_credential_session.refresh(credential)

    assert credential.encrypted_refresh_token is None
    assert credential.refresh_token_expires_at is None


def test_database_rejects_duplicate_connected_account_credentials(
    oauth_credential_session,
    credential_values,
):
    oauth_credential_session.add(OAuthCredential(**credential_values))

    oauth_credential_session.flush()

    oauth_credential_session.add(OAuthCredential(**credential_values))

    with pytest.raises(IntegrityError) as exc:
        oauth_credential_session.flush()

    assert exc.value.orig.sqlstate == "23505"

    oauth_credential_session.rollback()


def test_database_rejects_credentials_for_nonexistent_account(
    oauth_credential_session,
    credential_values,
):
    credential = OAuthCredential(**(credential_values | {"connected_account_id": uuid4()}))

    oauth_credential_session.add(credential)

    with pytest.raises(IntegrityError) as exc:
        oauth_credential_session.flush()

    assert exc.value.orig.sqlstate == "23503"

    oauth_credential_session.rollback()


@pytest.mark.parametrize(
    ("overrides", "constraint_name"),
    [
        (
            {"encrypted_access_token": ""},
            "ck_oauth_credentials_access_token_not_empty",
        ),
        (
            {"encrypted_refresh_token": ""},
            "ck_oauth_credentials_refresh_token_not_empty",
        ),
        (
            {"encrypted_refresh_token": None},
            "ck_oauth_credentials_refresh_expiry_requires_token",
        ),
    ],
)
def test_database_rejects_inconsistent_credential_values(
    oauth_credential_session,
    credential_values,
    overrides,
    constraint_name,
):
    credential = OAuthCredential(**(credential_values | overrides))

    oauth_credential_session.add(credential)

    with pytest.raises(IntegrityError) as exc:
        oauth_credential_session.flush()

    assert exc.value.orig.sqlstate == "23514"

    assert exc.value.orig.diag.constraint_name == constraint_name

    oauth_credential_session.rollback()


@pytest.mark.parametrize(
    "column_name",
    [
        "encrypted_access_token",
        "granted_scopes",
    ],
)
def test_database_rejects_missing_required_credential_values(
    oauth_credential_session,
    credential_values,
    column_name,
):
    credential = OAuthCredential(**(credential_values | {column_name: None}))

    oauth_credential_session.add(credential)

    with pytest.raises(IntegrityError) as exc:
        oauth_credential_session.flush()

    assert exc.value.orig.sqlstate == "23502"
    assert exc.value.orig.diag.column_name == column_name

    oauth_credential_session.rollback()


def test_credential_scope_update_refreshes_timestamp(
    oauth_credential_session,
    credential_values,
):
    previous_timestamp = datetime(2000, 1, 1, tzinfo=UTC)

    credential = OAuthCredential(
        **credential_values,
        updated_at=previous_timestamp,
    )

    oauth_credential_session.add(credential)
    oauth_credential_session.flush()
    oauth_credential_session.refresh(credential)

    original_created_at = credential.created_at

    credential.granted_scopes = [
        "https://www.googleapis.com/auth/gmail.readonly",
    ]

    oauth_credential_session.flush()
    oauth_credential_session.refresh(credential)

    assert credential.granted_scopes == [
        "https://www.googleapis.com/auth/gmail.readonly",
    ]

    assert credential.updated_at > previous_timestamp
    assert credential.created_at == original_created_at


def test_deleting_account_removes_only_its_credentials(
    oauth_credential_session,
    connected_account,
    credential_values,
):
    another_account = ConnectedAccount(
        user_id=connected_account.user_id,
        provider="google",
        provider_subject="another-account",
        email="another@example.com",
    )

    oauth_credential_session.add(another_account)
    oauth_credential_session.flush()

    first_credential = OAuthCredential(**credential_values)

    second_credential = OAuthCredential(
        **(
            credential_values
            | {
                "connected_account_id": another_account.id,
            }
        )
    )

    oauth_credential_session.add_all([first_credential, second_credential])

    oauth_credential_session.flush()

    first_id = first_credential.id
    second_id = second_credential.id
    owner_id = connected_account.user_id

    oauth_credential_session.delete(connected_account)
    oauth_credential_session.flush()
    oauth_credential_session.expunge_all()

    assert (
        oauth_credential_session.get(
            OAuthCredential,
            first_id,
        )
        is None
    )

    assert (
        oauth_credential_session.get(
            OAuthCredential,
            second_id,
        )
        is not None
    )

    assert (
        oauth_credential_session.get(
            User,
            owner_id,
        )
        is not None
    )


def test_oauth_credential_migration_can_be_downgraded(
    oauth_credential_connection,
):
    assert inspect(oauth_credential_connection).has_table("oauth_credentials")

    config = create_alembic_config()

    config.attributes["connection"] = oauth_credential_connection

    command.downgrade(config, PREVIOUS_REVISION)

    inspector = inspect(oauth_credential_connection)

    assert not inspector.has_table("oauth_credentials")
    assert inspector.has_table("connected_accounts")
    assert inspector.has_table("users")

    assert (
        MigrationContext.configure(oauth_credential_connection).get_current_revision()
        == PREVIOUS_REVISION
    )
