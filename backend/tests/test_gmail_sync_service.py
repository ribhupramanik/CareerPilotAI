from base64 import urlsafe_b64encode
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.auth.google_credential_service import (
    GoogleCredentialService,
    GooglePermissionRequiredError,
    GoogleReconnectRequiredError,
)
from app.auth.google_oauth import GoogleOAuthPurpose
from app.auth.google_token_client import (
    GoogleRefreshTokenResponse,
    GoogleTokenClient,
)
from app.core.encryption import TokenCipher
from app.core.oauth_encryption import OAuthTokenCipher
from app.gmail.client import (
    GmailAPIError,
    GmailAuthenticationError,
    GmailClient,
    GmailMessage,
    GmailMessageNotFoundError,
    GmailMessagePage,
    GmailMessageReference,
    GmailQuotaError,
)
from app.gmail.encryption import (
    GmailContentCipher,
    GmailContentEncryptionError,
)
from app.gmail.sync_service import (
    GmailSyncError,
    GmailSyncService,
)
from app.models.gmail_email import GmailEmail
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email import GmailEmailRepository
from app.repositories.oauth_credential import OAuthCredentialRepository
from app.repositories.user import UserRepository

ACCESS_TOKEN = SecretStr("synthetic-access-token")
REFRESH_TOKEN = SecretStr("synthetic-refresh-token")
REFRESHED_TOKEN = SecretStr("synthetic-refreshed-token")

GMAIL_READ_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"

EXPECTED_JOB_QUERY = (
    "newer_than:90d {subject:application subject:interview "
    'subject:"thank you for applying" subject:assessment '
    "subject:recruitment}"
)


def _message(message_id):
    body = f"Your technical interview for {message_id} is scheduled."

    encoded_body = urlsafe_b64encode(body.encode("utf-8")).decode("ascii")

    return GmailMessage(
        id=message_id,
        thread_id=f"thread-{message_id}",
        internal_date=datetime(2026, 12, 22, 9, 0, tzinfo=UTC),
        label_ids=("INBOX",),
        snippet="Interview scheduled",
        payload={
            "mimeType": "text/plain",
            "headers": [
                {
                    "name": "Subject",
                    "value": f"Interview invitation {message_id}",
                },
                {
                    "name": "From",
                    "value": "Recruitment <jobs@example.com>",
                },
                {
                    "name": "Content-Type",
                    "value": "text/plain; charset=UTF-8",
                },
            ],
            "body": {
                "data": encoded_body,
                "size": len(body.encode("utf-8")),
            },
        },
    )


def _set_page(
    context,
    *message_ids,
    next_page_token=None,
):
    context.gmail_client.list_messages.return_value = GmailMessagePage(
        messages=tuple(
            GmailMessageReference(
                id=message_id,
                thread_id=f"thread-{message_id}",
            )
            for message_id in message_ids
        ),
        next_page_token=next_page_token,
        result_size_estimate=100,
    )


def _seed_credentials(context, **overrides):
    values = {
        "user_id": context.user_id,
        "account_id": context.account_id,
        "access_token": ACCESS_TOKEN,
        "refresh_token": REFRESH_TOKEN,
        "expires_at": datetime.now(UTC) + timedelta(hours=1),
        "granted_scopes": [GMAIL_READ_SCOPE],
    }

    values.update(overrides)

    with context.session_factory() as session:
        repository = OAuthCredentialRepository(
            session,
            OAuthTokenCipher(context.token_cipher),
        )

        result = repository.save(**values)

        assert result is not None

        session.commit()


@pytest.fixture
def sync_context(gmail_email_connection):
    session_factory = sessionmaker(
        bind=gmail_email_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    token_cipher = TokenCipher(SecretStr(Fernet.generate_key().decode("ascii")))

    email_cipher = GmailContentCipher(TokenCipher(SecretStr(Fernet.generate_key().decode("ascii"))))

    token_client = Mock(spec=GoogleTokenClient)
    gmail_client = Mock(spec=GmailClient)

    real_credential_service = GoogleCredentialService(
        session_factory=session_factory,
        token_cipher=token_cipher,
        token_client=token_client,
    )

    credential_service = Mock(
        spec=GoogleCredentialService,
        wraps=real_credential_service,
    )

    service = GmailSyncService(
        session_factory=session_factory,
        credential_service=credential_service,
        gmail_client=gmail_client,
        email_cipher=email_cipher,
    )

    with session_factory() as session:
        users = UserRepository(session)
        accounts = ConnectedAccountRepository(session)

        user = users.create(email="sync-owner@example.com")

        other_user = users.create(email="sync-other@example.com")

        account = accounts.create(
            user_id=user.id,
            provider="google",
            provider_subject="sync-google-subject",
            email=user.email,
        )

        session.commit()

    context = SimpleNamespace(
        session_factory=session_factory,
        token_cipher=token_cipher,
        email_cipher=email_cipher,
        token_client=token_client,
        gmail_client=gmail_client,
        credential_service=credential_service,
        service=service,
        user_id=user.id,
        account_id=account.id,
        other_user_id=other_user.id,
    )

    _seed_credentials(context)

    _set_page(
        context,
        "message-1",
        "message-2",
        next_page_token="next-page",
    )

    gmail_client.get_message.side_effect = lambda *, access_token, message_id: _message(message_id)

    return context


def _sync(context, **overrides):
    values = {
        "user_id": context.user_id,
        "account_id": context.account_id,
    }

    values.update(overrides)

    return context.service.sync_page(**values)


def _count_emails(context):
    with context.session_factory() as session:
        return session.scalar(
            select(func.count())
            .select_from(GmailEmail)
            .where(GmailEmail.connected_account_id == context.account_id)
        )


def test_sync_page_persists_extracted_emails(sync_context):
    context = sync_context

    result = _sync(
        context,
        page_token="previous-page",
        page_size=2,
    )

    assert result.listed_count == 2
    assert result.created_count == 2
    assert result.duplicate_count == 0
    assert result.unavailable_count == 0
    assert result.next_page_token == "next-page"

    context.credential_service.get_access_token.assert_called_once_with(
        user_id=context.user_id,
        account_id=context.account_id,
        purpose=GoogleOAuthPurpose.GMAIL_READ,
    )

    context.gmail_client.list_messages.assert_called_once_with(
        access_token=ACCESS_TOKEN,
        query=EXPECTED_JOB_QUERY,
        page_token="previous-page",
        max_results=2,
    )

    assert context.gmail_client.get_message.call_count == 2
    assert _count_emails(context) == 2

    with context.session_factory() as session:
        repository = GmailEmailRepository(
            session,
            context.email_cipher,
        )

        for message_id in ("message-1", "message-2"):
            stored = repository.get_by_message_id(
                user_id=context.user_id,
                account_id=context.account_id,
                message_id=message_id,
            )

            assert stored is not None

            assert stored.content.subject == (f"Interview invitation {message_id}")

            assert stored.content.sender == ("Recruitment <jobs@example.com>")

            assert stored.content.body_text == (
                f"Your technical interview for {message_id} is scheduled."
            )


def test_sync_repeated_page_is_duplicate_safe(sync_context):
    context = sync_context

    first = _sync(context)
    second = _sync(context)

    assert first.created_count == 2
    assert second.created_count == 0
    assert second.duplicate_count == 2
    assert second.listed_count == 2
    assert second.unavailable_count == 0
    assert _count_emails(context) == 2


@pytest.mark.parametrize(
    "next_page_token",
    [None, "continuation-page"],
)
def test_sync_handles_empty_page(
    sync_context,
    next_page_token,
):
    context = sync_context

    _set_page(
        context,
        next_page_token=next_page_token,
    )

    result = _sync(context)

    assert result.listed_count == 0
    assert result.created_count == 0
    assert result.duplicate_count == 0
    assert result.unavailable_count == 0
    assert result.next_page_token == next_page_token

    context.gmail_client.get_message.assert_not_called()

    assert _count_emails(context) == 0


def test_sync_skips_unavailable_messages(sync_context):
    context = sync_context

    context.gmail_client.get_message.side_effect = [
        GmailMessageNotFoundError("Gmail message was not found"),
        _message("message-2"),
    ]

    result = _sync(context)

    assert result.listed_count == 2
    assert result.created_count == 1
    assert result.duplicate_count == 0
    assert result.unavailable_count == 1
    assert result.next_page_token == "next-page"

    assert _count_emails(context) == 1


def test_sync_requires_gmail_read_permission(sync_context):
    context = sync_context

    _seed_credentials(
        context,
        granted_scopes=[GMAIL_SEND_SCOPE],
    )

    with pytest.raises(GooglePermissionRequiredError):
        _sync(context)

    context.gmail_client.list_messages.assert_not_called()
    context.gmail_client.get_message.assert_not_called()

    assert _count_emails(context) == 0


@pytest.mark.parametrize(
    "binding",
    ["different_user", "unknown_account"],
)
def test_sync_enforces_account_ownership(
    sync_context,
    binding,
):
    context = sync_context

    overrides = (
        {"user_id": context.other_user_id}
        if binding == "different_user"
        else {"account_id": uuid4()}
    )

    with pytest.raises(GoogleReconnectRequiredError):
        _sync(context, **overrides)

    context.gmail_client.list_messages.assert_not_called()
    context.gmail_client.get_message.assert_not_called()

    assert _count_emails(context) == 0


@pytest.mark.parametrize(
    "page_size",
    [0, 51, True, 1.5, "2"],
)
def test_sync_rejects_invalid_page_size(
    sync_context,
    page_size,
):
    context = sync_context

    with pytest.raises(GmailSyncError):
        _sync(context, page_size=page_size)

    context.credential_service.get_access_token.assert_not_called()
    context.gmail_client.list_messages.assert_not_called()


@pytest.mark.parametrize(
    "page_token",
    ["", " ", 123, "x" * 4097],
)
def test_sync_rejects_invalid_page_token(
    sync_context,
    page_token,
):
    context = sync_context

    with pytest.raises(GmailSyncError):
        _sync(context, page_token=page_token)

    context.credential_service.get_access_token.assert_not_called()
    context.gmail_client.list_messages.assert_not_called()


def test_sync_rejects_oversized_provider_page(sync_context):
    context = sync_context

    with pytest.raises(GmailSyncError):
        _sync(context, page_size=1)

    context.gmail_client.get_message.assert_not_called()

    assert _count_emails(context) == 0


def test_sync_rejects_repeated_pagination_token(sync_context):
    context = sync_context

    with pytest.raises(GmailSyncError):
        _sync(context, page_token="next-page")

    context.gmail_client.get_message.assert_not_called()

    assert _count_emails(context) == 0


def test_sync_propagates_listing_failure(sync_context):
    context = sync_context

    context.gmail_client.list_messages.side_effect = GmailQuotaError(
        "Gmail API quota limit reached"
    )

    with pytest.raises(GmailQuotaError):
        _sync(context)

    context.gmail_client.get_message.assert_not_called()

    assert _count_emails(context) == 0


@pytest.mark.parametrize(
    "error_type",
    [
        GmailAuthenticationError,
        GmailQuotaError,
        GmailAPIError,
    ],
)
def test_sync_aborts_page_on_retrieval_failure(
    sync_context,
    error_type,
):
    context = sync_context

    context.gmail_client.get_message.side_effect = [
        _message("message-1"),
        error_type("Gmail request failed"),
    ]

    with pytest.raises(error_type):
        _sync(context)

    assert _count_emails(context) == 0


@pytest.mark.parametrize(
    "failure",
    ["database", "encryption", "missing_owner"],
)
def test_sync_rolls_back_page_on_persistence_failure(
    sync_context,
    monkeypatch,
    failure,
):
    context = sync_context

    original_save = GmailEmailRepository.save

    def fail_second_save(self, **values):
        if values["content"].message_id == "message-2":
            if failure == "database":
                raise SQLAlchemyError("sensitive-test-detail")

            if failure == "encryption":
                raise GmailContentEncryptionError("sensitive-test-detail")

            return None

        return original_save(self, **values)

    monkeypatch.setattr(
        GmailEmailRepository,
        "save",
        fail_second_save,
    )

    with pytest.raises(GmailSyncError) as error:
        _sync(context)

    assert "sensitive-test-detail" not in str(error.value)

    assert _count_emails(context) == 0


def test_sync_automatically_refreshes_expired_token(
    sync_context,
):
    context = sync_context

    _seed_credentials(
        context,
        expires_at=datetime.now(UTC) - timedelta(minutes=5),
    )

    context.token_client.refresh_access_token.return_value = GoogleRefreshTokenResponse(
        access_token=REFRESHED_TOKEN,
        refresh_token=None,
        token_type="Bearer",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        refresh_token_expires_at=None,
        granted_scopes=(GMAIL_READ_SCOPE,),
    )

    result = _sync(context)

    assert result.created_count == 2

    context.token_client.refresh_access_token.assert_called_once_with(
        refresh_token=REFRESH_TOKEN,
    )

    context.gmail_client.list_messages.assert_called_once_with(
        access_token=REFRESHED_TOKEN,
        query=EXPECTED_JOB_QUERY,
        page_token=None,
        max_results=25,
    )

    assert _count_emails(context) == 2
