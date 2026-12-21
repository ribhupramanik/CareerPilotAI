from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.auth.google_credential_service import (
    GoogleCredentialError,
    GoogleCredentialService,
    GooglePermissionRequiredError,
    GoogleReconnectRequiredError,
)
from app.auth.google_oauth import PURPOSE_SCOPES, GoogleOAuthPurpose
from app.auth.google_token_client import (
    GoogleRefreshTokenRejectedError,
    GoogleRefreshTokenResponse,
    GoogleTokenClient,
    GoogleTokenRefreshError,
)
from app.core.encryption import TokenCipher
from app.core.oauth_encryption import OAuthTokenCipher
from app.models import OAuthCredential
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.oauth_credential import OAuthCredentialRepository
from app.repositories.user import UserRepository

GMAIL_READ_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar.events"

ACCESS_TOKEN = SecretStr("original-test-access-token")
REFRESH_TOKEN = SecretStr("original-test-refresh-token")
NEW_ACCESS_TOKEN = SecretStr("refreshed-test-access-token")
NEW_REFRESH_TOKEN = SecretStr("rotated-test-refresh-token")


@pytest.fixture
def credential_context(oauth_credential_connection):
    session_factory = sessionmaker(
        bind=oauth_credential_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    cipher = TokenCipher(SecretStr(Fernet.generate_key().decode("ascii")))

    token_client = Mock(spec=GoogleTokenClient)

    refresh_response = GoogleRefreshTokenResponse(
        access_token=NEW_ACCESS_TOKEN,
        refresh_token=None,
        token_type="Bearer",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        refresh_token_expires_at=None,
        granted_scopes=(GMAIL_READ_SCOPE,),
    )

    token_client.refresh_access_token.return_value = refresh_response

    service = GoogleCredentialService(
        session_factory=session_factory,
        token_cipher=cipher,
        token_client=token_client,
    )

    with session_factory() as session:
        users = UserRepository(session)
        accounts = ConnectedAccountRepository(session)

        owner = users.create(email="owner@example.com")

        other_user = users.create(email="other@example.com")

        account = accounts.create(
            user_id=owner.id,
            provider="google",
            provider_subject="test-google-subject",
            email=owner.email,
        )

        session.commit()

    return SimpleNamespace(
        session_factory=session_factory,
        cipher=cipher,
        token_client=token_client,
        refresh_response=refresh_response,
        service=service,
        user_id=owner.id,
        account_id=account.id,
        other_user_id=other_user.id,
    )


def seed_credentials(context, **overrides):
    values = {
        "user_id": context.user_id,
        "account_id": context.account_id,
        "access_token": ACCESS_TOKEN,
        "refresh_token": REFRESH_TOKEN,
        "expires_at": datetime.now(UTC) - timedelta(minutes=2),
        "refresh_token_expires_at": (datetime.now(UTC) + timedelta(days=7)),
        "granted_scopes": [
            GMAIL_READ_SCOPE,
            CALENDAR_SCOPE,
        ],
    }

    values.update(overrides)

    with context.session_factory() as session:
        repository = OAuthCredentialRepository(
            session,
            OAuthTokenCipher(context.cipher),
        )

        credential_id = repository.save(**values)

        assert credential_id is not None

        session.commit()

    return credential_id


def read_credentials(context):
    with context.session_factory() as session:
        repository = OAuthCredentialRepository(
            session,
            OAuthTokenCipher(context.cipher),
        )

        return repository.get_credentials(
            user_id=context.user_id,
            account_id=context.account_id,
        )


def get_access_token(context, **overrides):
    values = {
        "user_id": context.user_id,
        "account_id": context.account_id,
        "purpose": GoogleOAuthPurpose.GMAIL_READ,
    }

    values.update(overrides)

    return context.service.get_access_token(**values)


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_service_reuses_valid_access_token(
    credential_context,
    purpose,
):
    context = credential_context

    seed_credentials(
        context,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        granted_scopes=[PURPOSE_SCOPES[purpose][-1]],
    )

    before = read_credentials(context)

    token = get_access_token(
        context,
        purpose=purpose,
    )

    assert token == ACCESS_TOKEN

    context.token_client.refresh_access_token.assert_not_called()

    assert read_credentials(context) == before


@pytest.mark.parametrize("remaining_seconds", [-120, 30])
@pytest.mark.parametrize("known_refresh_expiry", [True, False])
def test_service_refreshes_expired_or_expiring_access_token(
    credential_context,
    remaining_seconds,
    known_refresh_expiry,
):
    context = credential_context

    seed_credentials(
        context,
        expires_at=(datetime.now(UTC) + timedelta(seconds=remaining_seconds)),
        refresh_token_expires_at=(
            datetime.now(UTC) + timedelta(days=7) if known_refresh_expiry else None
        ),
    )

    before = read_credentials(context)

    token = get_access_token(context)

    assert token == NEW_ACCESS_TOKEN

    context.token_client.refresh_access_token.assert_called_once_with(
        refresh_token=REFRESH_TOKEN,
    )

    stored = read_credentials(context)

    assert stored.id == before.id
    assert stored.access_token == NEW_ACCESS_TOKEN
    assert stored.refresh_token == REFRESH_TOKEN

    assert stored.expires_at == context.refresh_response.expires_at

    assert stored.refresh_token_expires_at == (before.refresh_token_expires_at)

    assert stored.granted_scopes == (GMAIL_READ_SCOPE,)

    with context.session_factory() as session:
        credential = session.get(OAuthCredential, stored.id)

        assert credential.encrypted_access_token != (NEW_ACCESS_TOKEN.get_secret_value())

    assert get_access_token(context) == NEW_ACCESS_TOKEN

    context.token_client.refresh_access_token.assert_called_once()


@pytest.mark.parametrize("known_expiry", [True, False])
def test_service_persists_rotated_refresh_token(
    credential_context,
    known_expiry,
):
    context = credential_context

    seed_credentials(context)

    new_expiry = datetime.now(UTC) + timedelta(days=14) if known_expiry else None

    context.token_client.refresh_access_token.return_value = replace(
        context.refresh_response,
        refresh_token=NEW_REFRESH_TOKEN,
        refresh_token_expires_at=new_expiry,
    )

    assert get_access_token(context) == NEW_ACCESS_TOKEN

    stored = read_credentials(context)

    assert stored.access_token == NEW_ACCESS_TOKEN
    assert stored.refresh_token == NEW_REFRESH_TOKEN
    assert stored.refresh_token_expires_at == new_expiry

    with context.session_factory() as session:
        credential = session.get(OAuthCredential, stored.id)

        assert credential.encrypted_refresh_token != (NEW_REFRESH_TOKEN.get_secret_value())


@pytest.mark.parametrize("expired", [True, False])
def test_service_rejects_missing_required_permission(
    credential_context,
    expired,
):
    context = credential_context

    seed_credentials(
        context,
        expires_at=(
            datetime.now(UTC) - timedelta(minutes=5)
            if expired
            else datetime.now(UTC) + timedelta(hours=1)
        ),
        granted_scopes=[GMAIL_SEND_SCOPE],
    )

    with pytest.raises(GooglePermissionRequiredError):
        get_access_token(context)

    context.token_client.refresh_access_token.assert_not_called()


def test_service_rejects_missing_credentials(credential_context):
    context = credential_context

    with pytest.raises(GoogleReconnectRequiredError):
        get_access_token(context)

    context.token_client.refresh_access_token.assert_not_called()


@pytest.mark.parametrize("binding", ["different_user", "unknown_account"])
def test_service_enforces_account_ownership(
    credential_context,
    binding,
):
    context = credential_context

    seed_credentials(context)

    overrides = (
        {"user_id": context.other_user_id}
        if binding == "different_user"
        else {"account_id": uuid4()}
    )

    before = read_credentials(context)

    with pytest.raises(GoogleReconnectRequiredError):
        get_access_token(context, **overrides)

    context.token_client.refresh_access_token.assert_not_called()

    assert read_credentials(context) == before


@pytest.mark.parametrize("condition", ["missing", "expired"])
def test_service_rejects_unusable_refresh_token(
    credential_context,
    condition,
):
    context = credential_context

    seed_credentials(
        context,
        refresh_token=(None if condition == "missing" else REFRESH_TOKEN),
        refresh_token_expires_at=(
            None if condition == "missing" else datetime.now(UTC) - timedelta(minutes=1)
        ),
    )

    with pytest.raises(GoogleReconnectRequiredError):
        get_access_token(context)

    context.token_client.refresh_access_token.assert_not_called()


def test_service_reuses_valid_access_token_with_expired_refresh_token(
    credential_context,
):
    context = credential_context

    seed_credentials(
        context,
        expires_at=datetime.now(UTC) + timedelta(minutes=30),
        refresh_token_expires_at=(datetime.now(UTC) - timedelta(minutes=1)),
    )

    assert get_access_token(context) == ACCESS_TOKEN

    context.token_client.refresh_access_token.assert_not_called()


def test_service_requires_reconnection_after_refresh_token_rejection(
    credential_context,
):
    context = credential_context

    seed_credentials(context)

    before = read_credentials(context)

    context.token_client.refresh_access_token.side_effect = GoogleRefreshTokenRejectedError(
        "sensitive-test-detail"
    )

    with pytest.raises(GoogleReconnectRequiredError) as error:
        get_access_token(context)

    assert "sensitive-test-detail" not in str(error.value)

    assert read_credentials(context) == before


def test_service_handles_temporary_refresh_failure(
    credential_context,
):
    context = credential_context

    seed_credentials(context)

    before = read_credentials(context)

    context.token_client.refresh_access_token.side_effect = GoogleTokenRefreshError(
        "sensitive-test-detail"
    )

    with pytest.raises(GoogleCredentialError) as error:
        get_access_token(context)

    assert not isinstance(
        error.value,
        GoogleReconnectRequiredError,
    )

    assert "sensitive-test-detail" not in str(error.value)

    assert read_credentials(context) == before


def test_service_persists_rotated_token_when_permission_is_lost(
    credential_context,
):
    context = credential_context

    seed_credentials(context)

    context.token_client.refresh_access_token.return_value = replace(
        context.refresh_response,
        refresh_token=NEW_REFRESH_TOKEN,
        granted_scopes=(CALENDAR_SCOPE,),
    )

    with pytest.raises(GooglePermissionRequiredError):
        get_access_token(context)

    stored = read_credentials(context)

    assert stored.access_token == NEW_ACCESS_TOKEN
    assert stored.refresh_token == NEW_REFRESH_TOKEN
    assert stored.granted_scopes == (CALENDAR_SCOPE,)

    with pytest.raises(GooglePermissionRequiredError):
        get_access_token(context)

    context.token_client.refresh_access_token.assert_called_once()


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.SIGN_IN,
        "unsupported-purpose",
    ],
)
def test_service_rejects_unsupported_credential_purpose(
    credential_context,
    purpose,
):
    context = credential_context

    seed_credentials(context)

    with pytest.raises(GoogleCredentialError):
        get_access_token(
            context,
            purpose=purpose,
        )

    context.token_client.refresh_access_token.assert_not_called()


def test_service_handles_credential_persistence_failure(
    credential_context,
    monkeypatch,
):
    context = credential_context

    seed_credentials(context)

    before = read_credentials(context)

    save = Mock(return_value=None)

    monkeypatch.setattr(
        OAuthCredentialRepository,
        "save",
        save,
    )

    with pytest.raises(GoogleCredentialError):
        get_access_token(context)

    save.assert_called_once()

    assert read_credentials(context) == before


def test_service_handles_corrupted_encrypted_credentials(
    credential_context,
):
    context = credential_context

    credential_id = seed_credentials(context)

    with context.session_factory() as session:
        credential = session.get(OAuthCredential, credential_id)

        credential.encrypted_access_token = "invalid-ciphertext"

        session.commit()

    with pytest.raises(GoogleCredentialError):
        get_access_token(context)

    context.token_client.refresh_access_token.assert_not_called()


def test_service_rolls_back_failed_database_commit(
    credential_context,
):
    context = credential_context

    seed_credentials(context)

    before = read_credentials(context)

    def fail_commit(session):
        raise SQLAlchemyError("sensitive-database-test-detail")

    event.listen(
        context.session_factory,
        "before_commit",
        fail_commit,
    )

    try:
        with pytest.raises(GoogleCredentialError) as error:
            get_access_token(context)

        assert "sensitive-database-test-detail" not in str(error.value)

    finally:
        event.remove(
            context.session_factory,
            "before_commit",
            fail_commit,
        )

    assert read_credentials(context) == before


def test_service_rejects_already_expired_refreshed_access_token(
    credential_context,
):
    context = credential_context

    seed_credentials(context)

    context.token_client.refresh_access_token.return_value = replace(
        context.refresh_response,
        refresh_token=NEW_REFRESH_TOKEN,
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    with pytest.raises(
        GoogleCredentialError,
        match="Refreshed Google access token has expired",
    ):
        get_access_token(context)

    stored = read_credentials(context)

    assert stored.refresh_token == NEW_REFRESH_TOKEN


@pytest.mark.parametrize("known_expiry", [True, False])
def test_service_updates_existing_refresh_token_expiry(
    credential_context,
    known_expiry,
):
    context = credential_context

    seed_credentials(
        context,
        refresh_token_expires_at=(datetime.now(UTC) + timedelta(days=7) if known_expiry else None),
    )

    updated_expiry = datetime.now(UTC) + timedelta(days=3)

    context.token_client.refresh_access_token.return_value = replace(
        context.refresh_response,
        refresh_token=None,
        refresh_token_expires_at=updated_expiry,
    )

    token = get_access_token(context)

    assert token == NEW_ACCESS_TOKEN

    stored = read_credentials(context)

    assert stored.access_token == NEW_ACCESS_TOKEN
    assert stored.refresh_token == REFRESH_TOKEN

    assert stored.refresh_token_expires_at == updated_expiry

    assert stored.granted_scopes == (GMAIL_READ_SCOPE,)

    context.token_client.refresh_access_token.assert_called_once_with(
        refresh_token=REFRESH_TOKEN,
    )
