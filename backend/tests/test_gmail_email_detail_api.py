from base64 import urlsafe_b64encode
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

import app.api.gmail as gmail_api
from app.auth.google_credential_service import (
    GoogleCredentialError,
    GoogleCredentialService,
)
from app.auth.google_token_client import GoogleTokenClient
from app.core.config import Settings
from app.core.encryption import create_token_cipher
from app.core.oauth_encryption import OAuthTokenCipher
from app.gmail.classification import (
    EmailCategory,
    EmailClassificationModelError,
)
from app.gmail.classification_service import (
    GmailClassificationService,
    GmailClassificationServiceError,
)
from app.gmail.client import (
    GmailAPIError,
    GmailAuthenticationError,
    GmailClient,
    GmailForbiddenError,
    GmailMessage,
    GmailMessageNotFoundError,
    GmailMessagePage,
    GmailMessageReference,
    GmailQuotaError,
)
from app.gmail.content import GmailEmailContent
from app.gmail.encryption import (
    GmailContentCipher,
    create_gmail_content_cipher,
)
from app.gmail.ollama_model import (
    OLLAMA_CLASSIFICATION_MODEL,
    OllamaEmailClassificationModel,
)
from app.gmail.sync_service import (
    JOB_EMAIL_QUERY,
    GmailSyncError,
    GmailSyncService,
)
from app.main import create_app
from app.models.auth_session import AuthSession
from app.models.gmail_email import GmailEmail
from app.repositories.auth_session import AuthSessionRepository
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email import GmailEmailRepository
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationRepository,
)
from app.repositories.oauth_credential import OAuthCredentialRepository
from app.repositories.user import UserRepository

TEST_ORIGIN = "http://testserver"
SESSION_COOKIE = "careerpilot_session"
PRODUCTION_SESSION_COOKIE = "__Host-careerpilot_session"
MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"


@pytest.fixture
def gmail_detail_context(
    gmail_email_classification_connection,
):
    session_factory = sessionmaker(
        bind=gmail_email_classification_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    encryption_key = SecretStr(Fernet.generate_key().decode("ascii"))

    cipher = create_gmail_content_cipher(encryption_key)

    settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
        email_encryption_key=encryption_key,
    )

    content = GmailEmailContent(
        message_id="detail-message-1",
        thread_id="detail-thread-1",
        received_at=datetime(
            2026,
            12,
            21,
            10,
            30,
            tzinfo=UTC,
        ),
        label_ids=("INBOX",),
        subject="Your application has been received",
        sender="Recruitment Team <careers@example.com>",
        body_text=(
            "Thank you for applying for the Python Developer "
            "position. We will review your application."
        ),
        snippet="Thank you for applying.",
        body_truncated=False,
    )

    with session_factory() as session:
        users = UserRepository(session)
        accounts = ConnectedAccountRepository(session)

        owner = users.create(
            email="detail-owner@example.com",
            display_name="Email Owner",
        )

        outsider = users.create(
            email="detail-outsider@example.com",
            display_name="Outsider",
        )

        account = accounts.create(
            user_id=owner.id,
            provider="google",
            provider_subject="detail-primary",
            email="detail-primary@example.com",
        )

        secondary_account = accounts.create(
            user_id=owner.id,
            provider="google",
            provider_subject="detail-secondary",
            email="detail-secondary@example.com",
        )

        outsider_account = accounts.create(
            user_id=outsider.id,
            provider="google",
            provider_subject="detail-outsider",
            email="detail-outsider@example.com",
        )

        saved = GmailEmailRepository(
            session,
            cipher,
        ).save(
            user_id=owner.id,
            account_id=account.id,
            content=content,
        )

        assert saved is not None

        issued = AuthSessionRepository(session).create(
            user_id=owner.id,
        )

        outsider_session = AuthSessionRepository(session).create(
            user_id=outsider.id,
        )

        stored_email = session.get(
            GmailEmail,
            saved.id,
        )

        assert stored_email is not None

        context = SimpleNamespace(
            session_factory=session_factory,
            encryption_key=encryption_key,
            user_id=owner.id,
            account_id=account.id,
            secondary_account_id=secondary_account.id,
            outsider_account_id=outsider_account.id,
            email_id=saved.id,
            issued=issued,
            outsider_session=outsider_session,
            content=content,
            ciphertext=stored_email.encrypted_content,
        )

        session.commit()

    application = create_app(settings)

    with TestClient(
        application,
        base_url=TEST_ORIGIN,
    ) as client:
        application.state.session_factory = session_factory

        context.application = application
        context.client = client

        yield context


def detail_path(
    context,
    *,
    account_id=None,
    email_id=None,
):
    account_id = account_id if account_id is not None else context.account_id

    email_id = email_id if email_id is not None else context.email_id

    return f"/gmail/accounts/{account_id}/emails/{email_id}"


def cookie_headers(
    issued,
    cookie_name=SESSION_COOKIE,
):
    return {
        "Cookie": (f"{cookie_name}={issued.token.get_secret_value()}"),
    }


def create_classification(
    context,
    *,
    reviewed=False,
):
    with context.session_factory() as session:
        repository = GmailEmailClassificationRepository(session)

        result = repository.save_prediction(
            user_id=context.user_id,
            account_id=context.account_id,
            email_id=context.email_id,
            predicted_category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
            model_name=MODEL_NAME,
            prompt_version="2",
            prompt_sha256="a" * 64,
        )

        assert result is not None

        if reviewed:
            review = repository.review(
                user_id=context.user_id,
                account_id=context.account_id,
                email_id=context.email_id,
                reviewed_category=EmailCategory.APPLICATION_UPDATE,
            )

            assert review is not None

        classification = repository.get_by_email_id(
            user_id=context.user_id,
            account_id=context.account_id,
            email_id=context.email_id,
        )

        session.commit()

        return classification


@pytest.mark.parametrize(
    "review_state",
    [
        "unclassified",
        "pending",
        "reviewed",
    ],
)
def test_detail_returns_owned_email_and_classification(
    gmail_detail_context,
    review_state,
):
    context = gmail_detail_context

    original = None

    if review_state != "unclassified":
        original = create_classification(
            context,
            reviewed=review_state == "reviewed",
        )

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    payload = response.json()

    assert set(payload) == {
        "id",
        "account_id",
        "received_at",
        "subject",
        "sender",
        "body_text",
        "body_truncated",
        "classification",
    }

    assert payload["id"] == str(context.email_id)
    assert payload["account_id"] == str(context.account_id)

    assert datetime.fromisoformat(payload["received_at"]) == context.content.received_at

    assert payload["subject"] == context.content.subject
    assert payload["sender"] == context.content.sender
    assert payload["body_text"] == context.content.body_text
    assert payload["body_truncated"] is False

    classification = payload["classification"]

    if original is None:
        assert classification is None
    else:
        assert classification["predicted_category"] == (original.predicted_category.value)

        assert classification["model_name"] == MODEL_NAME
        assert classification["prompt_version"] == "2"
        assert classification["prompt_sha256"] == "a" * 64
        assert classification["review_status"] == review_state

        assert datetime.fromisoformat(classification["classified_at"]) == original.classified_at

        if review_state == "reviewed":
            assert classification["reviewed_category"] == (EmailCategory.APPLICATION_UPDATE.value)

            assert datetime.fromisoformat(classification["reviewed_at"]) == original.reviewed_at
        else:
            assert classification["reviewed_category"] is None
            assert classification["reviewed_at"] is None

    assert context.ciphertext not in response.text

    assert context.issued.token.get_secret_value() not in response.text

    assert context.encryption_key.get_secret_value() not in response.text

    assert context.content.message_id not in response.text
    assert context.content.thread_id not in response.text


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_cookie",
        "invalid_cookie",
        "unknown_cookie",
        "bearer_token",
    ],
)
def test_detail_requires_authenticated_session(
    gmail_detail_context,
    scenario,
):
    context = gmail_detail_context

    headers = {
        "missing_cookie": {},
        "invalid_cookie": {
            "Cookie": f"{SESSION_COOKIE}=invalid-token",
        },
        "unknown_cookie": {
            "Cookie": f"{SESSION_COOKIE}={'a' * 43}",
        },
        "bearer_token": {
            "Authorization": (f"Bearer {context.issued.token.get_secret_value()}"),
        },
    }

    response = context.client.get(
        detail_path(context),
        headers=headers[scenario],
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Authentication required",
    }

    assert context.content.body_text not in response.text


@pytest.mark.parametrize(
    "scenario",
    [
        "expired",
        "revoked",
    ],
)
def test_detail_rejects_inactive_session(
    gmail_detail_context,
    scenario,
):
    context = gmail_detail_context

    token = context.issued.token.get_secret_value()

    with context.session_factory() as session:
        if scenario == "expired":
            digest = sha256(token.encode("utf-8")).hexdigest()

            record = session.get(
                AuthSession,
                digest,
            )

            assert record is not None

            record.expires_at = datetime.now(UTC) - timedelta(minutes=1)

        else:
            revoked = AuthSessionRepository(session).revoke(
                token=token,
            )

            assert revoked is True

        session.commit()

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "wrong_owned_account",
        "foreign_account",
        "missing_account",
        "missing_email",
    ],
)
def test_detail_rejects_unauthorized_email_access(
    gmail_detail_context,
    scenario,
    monkeypatch,
):
    context = gmail_detail_context

    create_classification(context)

    decrypt = Mock(side_effect=AssertionError("Unauthorized content must not be decrypted"))

    monkeypatch.setattr(
        GmailContentCipher,
        "decrypt",
        decrypt,
    )

    issued = context.outsider_session if scenario == "wrong_user" else context.issued

    overrides = {
        "wrong_user": {},
        "wrong_owned_account": {
            "account_id": context.secondary_account_id,
        },
        "foreign_account": {
            "account_id": context.outsider_account_id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
        "missing_email": {
            "email_id": uuid4(),
        },
    }

    response = context.client.get(
        detail_path(
            context,
            **overrides[scenario],
        ),
        headers=cookie_headers(issued),
    )

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Gmail email not found",
    }

    decrypt.assert_not_called()

    assert context.content.subject not in response.text
    assert context.content.body_text not in response.text


@pytest.mark.parametrize(
    "field",
    ["account_id", "email_id"],
)
def test_detail_rejects_invalid_path_identifier(
    gmail_detail_context,
    field,
):
    context = gmail_detail_context

    response = context.client.get(
        detail_path(
            context,
            **{field: "invalid-uuid"},
        ),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 422


def test_detail_handles_missing_email_encryption_key(
    gmail_detail_context,
):
    context = gmail_detail_context

    context.application.state.settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
        email_encryption_key=None,
    )

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Gmail email service unavailable",
    }


def test_detail_handles_corrupted_encrypted_content(
    gmail_detail_context,
):
    context = gmail_detail_context

    with context.session_factory() as session:
        email = session.get(
            GmailEmail,
            context.email_id,
        )

        assert email is not None

        email.encrypted_content = "invalid-private-ciphertext"

        session.commit()

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Gmail email service unavailable",
    }

    assert "invalid-private-ciphertext" not in response.text


def test_detail_handles_unavailable_database(
    gmail_detail_context,
):
    context = gmail_detail_context

    context.application.state.session_factory = None

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"


def test_detail_handles_authentication_database_failure(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    monkeypatch.setattr(
        AuthSessionRepository,
        "get_user_id",
        Mock(side_effect=SQLAlchemyError("Private authentication database failure")),
    )

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private authentication database failure" not in response.text


def test_detail_handles_email_database_failure(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    monkeypatch.setattr(
        GmailEmailRepository,
        "get_by_id",
        Mock(side_effect=SQLAlchemyError("Private email database failure")),
        raising=False,
    )

    response = context.client.get(
        detail_path(context),
        headers=cookie_headers(context.issued),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private email database failure" not in response.text


def test_production_detail_requires_production_session_cookie(
    gmail_detail_context,
):
    context = gmail_detail_context

    settings = Settings(
        _env_file=None,
        environment="production",
        database_url=None,
        email_encryption_key=context.encryption_key,
    )

    application = create_app(settings)

    with TestClient(
        application,
        base_url="https://careerpilot.example.com",
    ) as client:
        application.state.session_factory = context.session_factory

        invalid = client.get(
            detail_path(context),
            headers=cookie_headers(context.issued),
        )

        assert invalid.status_code == 401

        valid = client.get(
            detail_path(context),
            headers=cookie_headers(
                context.issued,
                PRODUCTION_SESSION_COOKIE,
            ),
        )

        assert valid.status_code == 200
        assert valid.headers["cache-control"] == "no-store"
        assert valid.json()["id"] == str(context.email_id)


def review_path(context, **overrides):
    return f"{detail_path(context, **overrides)}/review"


def review_headers(issued):
    return {
        **cookie_headers(issued),
        "Origin": TEST_ORIGIN,
        "X-CareerPilot-CSRF": "1",
    }


def read_classification(context):
    with context.session_factory() as session:
        return GmailEmailClassificationRepository(session).get_by_email_id(
            user_id=context.user_id,
            account_id=context.account_id,
            email_id=context.email_id,
        )


def submit_review(
    context,
    *,
    category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    headers=None,
    **overrides,
):
    return context.client.post(
        review_path(context, **overrides),
        headers=(review_headers(context.issued) if headers is None else headers),
        json={
            "reviewed_category": category.value,
        },
    )


@pytest.mark.parametrize("category", list(EmailCategory))
def test_review_accepts_supported_category(
    gmail_detail_context,
    category,
):
    context = gmail_detail_context

    original = create_classification(context)

    response = submit_review(
        context,
        category=category,
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    payload = response.json()

    assert payload["review_status"] == "reviewed"
    assert payload["reviewed_category"] == category.value
    assert payload["reviewed_at"] is not None

    assert payload["predicted_category"] == (original.predicted_category.value)

    assert payload["model_name"] == original.model_name
    assert payload["prompt_version"] == original.prompt_version
    assert payload["prompt_sha256"] == original.prompt_sha256

    assert datetime.fromisoformat(payload["classified_at"]) == original.classified_at

    persisted = read_classification(context)

    assert persisted is not None
    assert persisted.reviewed_category is category
    assert persisted.review_status == "reviewed"

    assert datetime.fromisoformat(payload["reviewed_at"]) == persisted.reviewed_at

    assert context.content.body_text not in response.text
    assert context.ciphertext not in response.text


def test_review_is_idempotent(
    gmail_detail_context,
):
    context = gmail_detail_context

    create_classification(context)

    first = submit_review(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    second = submit_review(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()


def test_review_allows_user_to_correct_previous_review(
    gmail_detail_context,
):
    context = gmail_detail_context

    original = create_classification(context)

    first = submit_review(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    second = submit_review(
        context,
        category=EmailCategory.APPLICATION_UPDATE,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    payload = second.json()

    assert payload["reviewed_category"] == (EmailCategory.APPLICATION_UPDATE.value)

    assert payload["predicted_category"] == (original.predicted_category.value)

    assert datetime.fromisoformat(payload["reviewed_at"]) > datetime.fromisoformat(
        first.json()["reviewed_at"]
    )

    persisted = read_classification(context)

    assert persisted is not None

    assert persisted.reviewed_category is EmailCategory.APPLICATION_UPDATE

    assert persisted.predicted_category is original.predicted_category


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_cookie",
        "invalid_cookie",
        "bearer_token",
    ],
)
def test_review_requires_authenticated_session(
    gmail_detail_context,
    scenario,
):
    context = gmail_detail_context

    original = create_classification(context)

    authentication_headers = {
        "missing_cookie": {},
        "invalid_cookie": {
            "Cookie": f"{SESSION_COOKIE}=invalid-token",
        },
        "bearer_token": {
            "Authorization": (f"Bearer {context.issued.token.get_secret_value()}"),
        },
    }

    response = submit_review(
        context,
        headers={
            "Origin": TEST_ORIGIN,
            "X-CareerPilot-CSRF": "1",
            **authentication_headers[scenario],
        },
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"
    assert read_classification(context) == original


@pytest.mark.parametrize(
    "headers",
    [
        {
            "Origin": TEST_ORIGIN,
        },
        {
            "X-CareerPilot-CSRF": "1",
        },
        {
            "Origin": TEST_ORIGIN,
            "X-CareerPilot-CSRF": "0",
        },
        {
            "Origin": "https://untrusted.example",
            "X-CareerPilot-CSRF": "1",
        },
        {
            "Origin": "null",
            "X-CareerPilot-CSRF": "1",
        },
    ],
)
def test_review_rejects_invalid_csrf_protection(
    gmail_detail_context,
    headers,
):
    context = gmail_detail_context

    original = create_classification(context)

    response = submit_review(
        context,
        headers={
            **cookie_headers(context.issued),
            **headers,
        },
    )

    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Invalid CSRF protection",
    }

    assert read_classification(context) == original


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"reviewed_category": "invalid-category"},
        {"reviewed_category": 123},
        {"reviewed_category": None},
        {
            "reviewed_category": "rejection",
            "predicted_category": "rejection",
        },
        {
            "reviewed_category": "offer",
            "user_id": "another-user",
        },
    ],
)
def test_review_rejects_invalid_payload(
    gmail_detail_context,
    payload,
):
    context = gmail_detail_context

    original = create_classification(context)

    response = context.client.post(
        review_path(context),
        headers=review_headers(context.issued),
        json=payload,
    )

    assert response.status_code == 422
    assert read_classification(context) == original


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "wrong_owned_account",
        "foreign_account",
        "missing_account",
        "missing_email",
    ],
)
def test_review_rejects_unauthorized_classification(
    gmail_detail_context,
    scenario,
):
    context = gmail_detail_context

    original = create_classification(context)

    issued = context.outsider_session if scenario == "wrong_user" else context.issued

    overrides = {
        "wrong_user": {},
        "wrong_owned_account": {
            "account_id": context.secondary_account_id,
        },
        "foreign_account": {
            "account_id": context.outsider_account_id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
        "missing_email": {
            "email_id": uuid4(),
        },
    }

    response = submit_review(
        context,
        category=EmailCategory.REJECTION,
        headers=review_headers(issued),
        **overrides[scenario],
    )

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Gmail email classification not found",
    }

    assert read_classification(context) == original


def test_review_rejects_unclassified_email(
    gmail_detail_context,
):
    context = gmail_detail_context

    response = submit_review(context)

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Gmail email classification not found",
    }

    assert read_classification(context) is None


def test_review_does_not_require_email_decryption(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    create_classification(context)

    context.application.state.settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
        email_encryption_key=None,
    )

    decrypt = Mock(
        side_effect=AssertionError("Classification review must not decrypt email content")
    )

    monkeypatch.setattr(
        GmailContentCipher,
        "decrypt",
        decrypt,
    )

    response = submit_review(context)

    assert response.status_code == 200
    assert response.json()["review_status"] == "reviewed"

    decrypt.assert_not_called()


def test_review_handles_unavailable_database(
    gmail_detail_context,
):
    context = gmail_detail_context

    original = create_classification(context)

    context.application.state.session_factory = None

    response = submit_review(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert read_classification(context) == original


def test_review_handles_repository_database_failure(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    original = create_classification(context)

    monkeypatch.setattr(
        GmailEmailClassificationRepository,
        "review",
        Mock(side_effect=SQLAlchemyError("Private review database failure")),
    )

    response = submit_review(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private review database failure" not in response.text

    assert read_classification(context) == original


def test_review_rolls_back_when_commit_fails(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    original = create_classification(context)

    opened_sessions = []

    def failing_session_factory():
        session = context.session_factory()
        opened_sessions.append(session)

        if len(opened_sessions) == 2:
            monkeypatch.setattr(
                session,
                "commit",
                Mock(side_effect=SQLAlchemyError("Private commit failure")),
            )

        return session

    context.application.state.session_factory = failing_session_factory

    response = submit_review(
        context,
        category=EmailCategory.REJECTION,
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private commit failure" not in response.text

    assert read_classification(context) == original


def email_list_path(context, *, account_id=None):
    resolved_account_id = account_id if account_id is not None else context.account_id

    return f"/gmail/accounts/{resolved_account_id}/emails"


def store_listing_email(
    context,
    *,
    message_id,
    received_at=None,
    user_id=None,
    account_id=None,
    review_state="unclassified",
):
    resolved_user_id = user_id if user_id is not None else context.user_id

    resolved_account_id = account_id if account_id is not None else context.account_id

    content = replace(
        context.content,
        message_id=message_id,
        thread_id=f"thread-{message_id}",
        received_at=(received_at if received_at is not None else context.content.received_at),
    )

    cipher = create_gmail_content_cipher(context.encryption_key)

    with context.session_factory() as session:
        saved = GmailEmailRepository(
            session,
            cipher,
        ).save(
            user_id=resolved_user_id,
            account_id=resolved_account_id,
            content=content,
        )

        assert saved is not None
        assert saved.created is True

        if review_state != "unclassified":
            repository = GmailEmailClassificationRepository(session)

            prediction = repository.save_prediction(
                user_id=resolved_user_id,
                account_id=resolved_account_id,
                email_id=saved.id,
                predicted_category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
                model_name=MODEL_NAME,
                prompt_version="2",
                prompt_sha256="a" * 64,
            )

            assert prediction is not None

            if review_state == "reviewed":
                reviewed = repository.review(
                    user_id=resolved_user_id,
                    account_id=resolved_account_id,
                    email_id=saved.id,
                    reviewed_category=EmailCategory.APPLICATION_UPDATE,
                )

                assert reviewed is not None

        session.commit()

        return saved.id


def list_emails(
    context,
    *,
    params=None,
    account_id=None,
    headers=None,
):
    return context.client.get(
        email_list_path(
            context,
            account_id=account_id,
        ),
        params=params,
        headers=(cookie_headers(context.issued) if headers is None else headers),
    )


def cursor_parameters(cursor):
    return {
        "before_received_at": cursor["received_at"],
        "before_email_id": cursor["email_id"],
    }


def test_email_list_returns_owned_email_summaries(
    gmail_detail_context,
):
    context = gmail_detail_context

    create_classification(context)

    unclassified_id = store_listing_email(
        context,
        message_id="listing-unclassified",
    )

    store_listing_email(
        context,
        message_id="listing-secondary",
        account_id=context.secondary_account_id,
    )

    store_listing_email(
        context,
        message_id="listing-outsider",
        user_id=context.outsider_session.user_id,
        account_id=context.outsider_account_id,
    )

    response = list_emails(context)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    payload = response.json()

    assert set(payload) == {
        "items",
        "next_cursor",
    }

    assert payload["next_cursor"] is None
    assert len(payload["items"]) == 2

    items = {item["id"]: item for item in payload["items"]}

    assert set(items) == {
        str(context.email_id),
        str(unclassified_id),
    }

    original = items[str(context.email_id)]

    assert set(original) == {
        "id",
        "received_at",
        "subject",
        "sender",
        "snippet",
        "body_truncated",
        "classification",
    }

    assert original["subject"] == context.content.subject
    assert original["sender"] == context.content.sender
    assert original["snippet"] == context.content.snippet
    assert original["body_truncated"] is False

    assert datetime.fromisoformat(original["received_at"]) == context.content.received_at

    assert original["classification"]["review_status"] == "pending"

    assert (
        original["classification"]["predicted_category"]
        == EmailCategory.APPLICATION_ACKNOWLEDGEMENT.value
    )

    assert items[str(unclassified_id)]["classification"] is None

    assert context.content.body_text not in response.text
    assert context.ciphertext not in response.text
    assert context.content.message_id not in response.text
    assert context.content.thread_id not in response.text

    assert context.issued.token.get_secret_value() not in response.text


def test_email_list_uses_stable_cursor_pagination(
    gmail_detail_context,
):
    context = gmail_detail_context

    newest_id = store_listing_email(
        context,
        message_id="listing-newest",
        received_at=(context.content.received_at + timedelta(hours=1)),
    )

    tied_first_id = store_listing_email(
        context,
        message_id="listing-tied-first",
    )

    tied_second_id = store_listing_email(
        context,
        message_id="listing-tied-second",
    )

    tied_ids = sorted(
        [
            context.email_id,
            tied_first_id,
            tied_second_id,
        ],
        reverse=True,
    )

    first = list_emails(
        context,
        params={"limit": 2},
    )

    assert first.status_code == 200

    first_page = first.json()

    assert [item["id"] for item in first_page["items"]] == [
        str(newest_id),
        str(tied_ids[0]),
    ]

    cursor = first_page["next_cursor"]

    assert cursor is not None

    assert cursor["email_id"] == str(tied_ids[0])

    assert datetime.fromisoformat(cursor["received_at"]) == context.content.received_at

    inserted_id = store_listing_email(
        context,
        message_id="listing-inserted-after-first-page",
        received_at=(context.content.received_at + timedelta(hours=2)),
    )

    second = list_emails(
        context,
        params={
            "limit": 2,
            **cursor_parameters(cursor),
        },
    )

    assert second.status_code == 200

    second_page = second.json()

    second_ids = [item["id"] for item in second_page["items"]]

    assert second_ids == [
        str(tied_ids[1]),
        str(tied_ids[2]),
    ]

    assert str(inserted_id) not in second_ids
    assert second_page["next_cursor"] is None


def test_email_list_uses_default_page_size(
    gmail_detail_context,
):
    context = gmail_detail_context

    for index in range(20):
        store_listing_email(
            context,
            message_id=f"listing-default-{index:02d}",
        )

    first = list_emails(context)

    assert first.status_code == 200

    first_page = first.json()

    assert len(first_page["items"]) == 20
    assert first_page["next_cursor"] is not None

    second = list_emails(
        context,
        params=cursor_parameters(first_page["next_cursor"]),
    )

    assert second.status_code == 200

    second_page = second.json()

    assert len(second_page["items"]) == 1
    assert second_page["next_cursor"] is None

    first_ids = {item["id"] for item in first_page["items"]}

    assert second_page["items"][0]["id"] not in first_ids


@pytest.mark.parametrize(
    "review_status",
    [
        "all",
        "unclassified",
        "pending",
        "reviewed",
    ],
)
def test_email_list_filters_by_review_status(
    gmail_detail_context,
    review_status,
):
    context = gmail_detail_context

    create_classification(context)

    reviewed_id = store_listing_email(
        context,
        message_id="listing-reviewed",
        review_state="reviewed",
    )

    unclassified_id = store_listing_email(
        context,
        message_id="listing-unclassified",
    )

    expected_ids = {
        "all": {
            str(context.email_id),
            str(reviewed_id),
            str(unclassified_id),
        },
        "unclassified": {
            str(unclassified_id),
        },
        "pending": {
            str(context.email_id),
        },
        "reviewed": {
            str(reviewed_id),
        },
    }

    response = list_emails(
        context,
        params={
            "review_status": review_status,
            "limit": 50,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert {item["id"] for item in payload["items"]} == expected_ids[review_status]

    assert payload["next_cursor"] is None


def test_email_list_returns_empty_owned_account(
    gmail_detail_context,
):
    context = gmail_detail_context

    response = list_emails(
        context,
        account_id=context.secondary_account_id,
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "items": [],
        "next_cursor": None,
    }


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_cookie",
        "invalid_cookie",
        "bearer_token",
    ],
)
def test_email_list_requires_authentication(
    gmail_detail_context,
    scenario,
):
    context = gmail_detail_context

    headers = {
        "missing_cookie": {},
        "invalid_cookie": {
            "Cookie": f"{SESSION_COOKIE}=invalid-token",
        },
        "bearer_token": {
            "Authorization": (f"Bearer {context.issued.token.get_secret_value()}"),
        },
    }

    response = list_emails(
        context,
        headers=headers[scenario],
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "foreign_account",
        "missing_account",
    ],
)
def test_email_list_rejects_unavailable_account(
    gmail_detail_context,
    scenario,
    monkeypatch,
):
    context = gmail_detail_context

    decrypt = Mock(side_effect=AssertionError("Unauthorized email content must not be decrypted"))

    monkeypatch.setattr(
        GmailContentCipher,
        "decrypt",
        decrypt,
    )

    arguments = {
        "wrong_user": {
            "headers": cookie_headers(context.outsider_session),
        },
        "foreign_account": {
            "account_id": context.outsider_account_id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
    }

    response = list_emails(
        context,
        **arguments[scenario],
    )

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Connected Gmail account not found",
    }

    decrypt.assert_not_called()


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 51},
        {"limit": "invalid"},
        {"review_status": "invalid-status"},
        {
            "before_received_at": "invalid-timestamp",
            "before_email_id": ("00000000-0000-0000-0000-000000000001"),
        },
        {
            "before_received_at": "2026-12-21T10:30:00",
            "before_email_id": ("00000000-0000-0000-0000-000000000001"),
        },
        {
            "before_received_at": "2026-12-21T10:30:00Z",
            "before_email_id": "invalid-uuid",
        },
        {
            "before_received_at": "2026-12-21T10:30:00Z",
        },
        {
            "before_email_id": ("00000000-0000-0000-0000-000000000001"),
        },
    ],
)
def test_email_list_rejects_invalid_query_parameters(
    gmail_detail_context,
    params,
):
    response = list_emails(
        gmail_detail_context,
        params=params,
    )

    assert response.status_code == 422


def test_email_list_decrypts_only_requested_page(
    gmail_detail_context,
):
    context = gmail_detail_context

    corrupted_id = store_listing_email(
        context,
        message_id="listing-corrupted-older-email",
        received_at=(context.content.received_at - timedelta(hours=1)),
    )

    with context.session_factory() as session:
        email = session.get(
            GmailEmail,
            corrupted_id,
        )

        assert email is not None

        email.encrypted_content = "invalid-private-list-ciphertext"

        session.commit()

    first = list_emails(
        context,
        params={"limit": 1},
    )

    assert first.status_code == 200

    first_page = first.json()

    assert len(first_page["items"]) == 1

    assert first_page["items"][0]["id"] == str(context.email_id)

    assert first_page["next_cursor"] is not None

    second = list_emails(
        context,
        params={
            "limit": 1,
            **cursor_parameters(first_page["next_cursor"]),
        },
    )

    assert second.status_code == 503
    assert second.headers["cache-control"] == "no-store"

    assert "invalid-private-list-ciphertext" not in second.text


def test_email_list_handles_missing_encryption_key(
    gmail_detail_context,
):
    context = gmail_detail_context

    context.application.state.settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
        email_encryption_key=None,
    )

    response = list_emails(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Gmail email service unavailable",
    }


def test_email_list_handles_unavailable_database(
    gmail_detail_context,
):
    context = gmail_detail_context

    context.application.state.session_factory = None

    response = list_emails(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"


def test_email_list_handles_repository_database_failure(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    monkeypatch.setattr(
        GmailEmailRepository,
        "list_page",
        Mock(side_effect=SQLAlchemyError("Private email listing database failure")),
        raising=False,
    )

    response = list_emails(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private email listing database failure" not in response.text


@pytest.fixture
def classification_api_context(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    model = Mock(spec=OllamaEmailClassificationModel)

    model.generate_json.return_value = '{"category":"application_acknowledgement"}'

    monkeypatch.setattr(
        gmail_api,
        "OllamaEmailClassificationModel",
        Mock(return_value=model),
        raising=False,
    )

    context.classification_model = model

    return context


def classification_batch_path(
    context,
    *,
    account_id=None,
):
    resolved_account_id = account_id if account_id is not None else context.account_id

    return f"/gmail/accounts/{resolved_account_id}/classify"


def submit_classification_batch(
    context,
    *,
    payload=None,
    headers=None,
    account_id=None,
):
    return context.client.post(
        classification_batch_path(
            context,
            account_id=account_id,
        ),
        headers=(review_headers(context.issued) if headers is None else headers),
        json={} if payload is None else payload,
    )


def read_api_classification(
    context,
    email_id,
):
    with context.session_factory() as session:
        return GmailEmailClassificationRepository(session).get_by_email_id(
            user_id=context.user_id,
            account_id=context.account_id,
            email_id=email_id,
        )


def test_classification_api_processes_owned_unclassified_emails(
    classification_api_context,
):
    context = classification_api_context

    original = create_classification(
        context,
        reviewed=True,
    )

    first_id = store_listing_email(
        context,
        message_id="api-classification-first",
    )

    second_id = store_listing_email(
        context,
        message_id="api-classification-second",
    )

    store_listing_email(
        context,
        message_id="api-classification-secondary",
        account_id=context.secondary_account_id,
    )

    store_listing_email(
        context,
        message_id="api-classification-outsider",
        account_id=context.outsider_account_id,
        user_id=context.outsider_session.user_id,
    )

    response = submit_classification_batch(
        context,
        payload={"limit": 25},
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "selected_count": 2,
        "created_count": 2,
        "existing_count": 0,
        "failed_count": 0,
        "unavailable_count": 0,
    }

    assert context.classification_model.generate_json.call_count == 2

    for email_id in [first_id, second_id]:
        classification = read_api_classification(
            context,
            email_id,
        )

        assert classification is not None

        assert classification.predicted_category is EmailCategory.APPLICATION_ACKNOWLEDGEMENT

        assert classification.model_name == OLLAMA_CLASSIFICATION_MODEL

        assert classification.review_status == "pending"
        assert classification.reviewed_category is None

    assert read_classification(context) == original

    assert context.content.body_text not in response.text
    assert context.content.subject not in response.text
    assert context.ciphertext not in response.text

    assert context.issued.token.get_secret_value() not in response.text


def test_classification_api_does_not_repeat_existing_inference(
    classification_api_context,
):
    context = classification_api_context

    first = submit_classification_batch(context)

    assert first.status_code == 200
    assert first.json()["created_count"] == 1

    original = read_classification(context)

    second = submit_classification_batch(context)

    assert second.status_code == 200

    assert second.json() == {
        "selected_count": 0,
        "created_count": 0,
        "existing_count": 0,
        "failed_count": 0,
        "unavailable_count": 0,
    }

    assert context.classification_model.generate_json.call_count == 1

    assert read_classification(context) == original


def test_classification_api_respects_requested_batch_limit(
    classification_api_context,
):
    context = classification_api_context

    newest_id = store_listing_email(
        context,
        message_id="api-classification-newest",
        received_at=(context.content.received_at + timedelta(hours=1)),
    )

    first = submit_classification_batch(
        context,
        payload={"limit": 1},
    )

    assert first.status_code == 200
    assert first.json()["selected_count"] == 1
    assert first.json()["created_count"] == 1

    assert (
        read_api_classification(
            context,
            newest_id,
        )
        is not None
    )

    assert read_classification(context) is None

    second = submit_classification_batch(context)

    assert second.status_code == 200
    assert second.json()["selected_count"] == 1
    assert second.json()["created_count"] == 1

    assert read_classification(context) is not None


def test_classification_api_returns_empty_batch(
    classification_api_context,
):
    context = classification_api_context

    response = submit_classification_batch(
        context,
        account_id=context.secondary_account_id,
    )

    assert response.status_code == 200

    assert response.json() == {
        "selected_count": 0,
        "created_count": 0,
        "existing_count": 0,
        "failed_count": 0,
        "unavailable_count": 0,
    }

    context.classification_model.generate_json.assert_not_called()


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_cookie",
        "invalid_cookie",
        "bearer_token",
    ],
)
def test_classification_api_requires_authentication(
    classification_api_context,
    scenario,
):
    context = classification_api_context

    authentication_headers = {
        "missing_cookie": {},
        "invalid_cookie": {
            "Cookie": f"{SESSION_COOKIE}=invalid-token",
        },
        "bearer_token": {
            "Authorization": (f"Bearer {context.issued.token.get_secret_value()}"),
        },
    }

    response = submit_classification_batch(
        context,
        headers={
            "Origin": TEST_ORIGIN,
            "X-CareerPilot-CSRF": "1",
            **authentication_headers[scenario],
        },
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"

    context.classification_model.generate_json.assert_not_called()

    assert read_classification(context) is None


@pytest.mark.parametrize(
    "headers",
    [
        {
            "Origin": TEST_ORIGIN,
        },
        {
            "X-CareerPilot-CSRF": "1",
        },
        {
            "Origin": TEST_ORIGIN,
            "X-CareerPilot-CSRF": "0",
        },
        {
            "Origin": "https://untrusted.example",
            "X-CareerPilot-CSRF": "1",
        },
        {
            "Origin": "null",
            "X-CareerPilot-CSRF": "1",
        },
    ],
)
def test_classification_api_rejects_invalid_csrf_protection(
    classification_api_context,
    headers,
):
    context = classification_api_context

    response = submit_classification_batch(
        context,
        headers={
            **cookie_headers(context.issued),
            **headers,
        },
    )

    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Invalid CSRF protection",
    }

    context.classification_model.generate_json.assert_not_called()

    assert read_classification(context) is None


@pytest.mark.parametrize(
    "payload",
    [
        {"limit": 0},
        {"limit": 26},
        {"limit": True},
        {"limit": 1.5},
        {"limit": "2"},
        {"limit": None},
        {
            "limit": 10,
            "user_id": "another-user",
        },
    ],
)
def test_classification_api_rejects_invalid_payload(
    classification_api_context,
    payload,
):
    context = classification_api_context

    response = submit_classification_batch(
        context,
        payload=payload,
    )

    assert response.status_code == 422

    context.classification_model.generate_json.assert_not_called()

    assert read_classification(context) is None


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "foreign_account",
        "missing_account",
    ],
)
def test_classification_api_rejects_unavailable_account(
    classification_api_context,
    scenario,
):
    context = classification_api_context

    arguments = {
        "wrong_user": {
            "headers": review_headers(context.outsider_session),
        },
        "foreign_account": {
            "account_id": context.outsider_account_id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
    }

    response = submit_classification_batch(
        context,
        **arguments[scenario],
    )

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Connected Gmail account not found",
    }

    context.classification_model.generate_json.assert_not_called()

    assert read_classification(context) is None


def test_classification_api_reports_partial_inference_failure(
    classification_api_context,
):
    context = classification_api_context

    failed_id = store_listing_email(
        context,
        message_id="api-classification-failure",
        received_at=(context.content.received_at + timedelta(hours=1)),
    )

    context.classification_model.generate_json.side_effect = [
        EmailClassificationModelError("Private model error details"),
        '{"category":"application_acknowledgement"}',
    ]

    response = submit_classification_batch(context)

    assert response.status_code == 200

    assert response.json() == {
        "selected_count": 2,
        "created_count": 1,
        "existing_count": 0,
        "failed_count": 1,
        "unavailable_count": 0,
    }

    assert "Private model error details" not in response.text

    assert (
        read_api_classification(
            context,
            failed_id,
        )
        is None
    )

    assert read_classification(context) is not None


def test_classification_api_handles_missing_encryption_key(
    classification_api_context,
):
    context = classification_api_context

    context.application.state.settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
        email_encryption_key=None,
    )

    response = submit_classification_batch(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    context.classification_model.generate_json.assert_not_called()

    assert read_classification(context) is None


def test_classification_api_handles_unavailable_database(
    classification_api_context,
):
    context = classification_api_context

    context.application.state.session_factory = None

    response = submit_classification_batch(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    context.classification_model.generate_json.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        SQLAlchemyError("Private classification database failure"),
        GmailClassificationServiceError("Private classification service failure"),
    ],
)
def test_classification_api_handles_service_failure(
    classification_api_context,
    monkeypatch,
    error,
):
    context = classification_api_context

    monkeypatch.setattr(
        GmailClassificationService,
        "classify_batch",
        Mock(side_effect=error),
    )

    response = submit_classification_batch(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert str(error) not in response.text

    context.classification_model.generate_json.assert_not_called()

    assert read_classification(context) is None


SYNC_ORIGIN = "http://127.0.0.1:8000"
SYNC_ACCESS_TOKEN = "synthetic-sync-access-token"
SYNC_REFRESH_TOKEN = "synthetic-sync-refresh-token"
SYNC_READ_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
SYNC_EMAIL_BODY = "We have received your Python Developer application."


def create_sync_settings(
    context,
    **overrides,
):
    arguments = {
        "_env_file": None,
        "environment": "test",
        "database_url": None,
        "email_encryption_key": context.encryption_key,
        "token_encryption_key": context.sync_token_key,
        "google_client_id": "synthetic-google-client-id",
        "google_client_secret": SecretStr("synthetic-google-client-secret"),
        "google_redirect_uri": (f"{SYNC_ORIGIN}/auth/google/callback"),
    }

    arguments.update(overrides)

    return Settings(**arguments)


def save_sync_credentials(
    context,
    *,
    scopes,
):
    cipher = OAuthTokenCipher(create_token_cipher(context.sync_token_key))

    with context.session_factory() as session:
        credential_id = OAuthCredentialRepository(
            session,
            cipher,
        ).save(
            user_id=context.user_id,
            account_id=context.account_id,
            access_token=SecretStr(SYNC_ACCESS_TOKEN),
            refresh_token=SecretStr(SYNC_REFRESH_TOKEN),
            expires_at=(datetime.now(UTC) + timedelta(hours=1)),
            granted_scopes=list(scopes),
        )

        assert credential_id is not None

        session.commit()


@pytest.fixture
def synchronization_api_context(
    gmail_detail_context,
    monkeypatch,
):
    context = gmail_detail_context

    context.sync_token_key = SecretStr(Fernet.generate_key().decode("ascii"))

    context.application.state.settings = create_sync_settings(context)

    save_sync_credentials(
        context,
        scopes=[SYNC_READ_SCOPE],
    )

    gmail_client = Mock(spec=GmailClient)

    gmail_client.list_messages.return_value = GmailMessagePage(
        messages=(),
        next_page_token=None,
        result_size_estimate=0,
    )

    token_client = Mock(spec=GoogleTokenClient)

    token_client.refresh_access_token.side_effect = AssertionError(
        "Valid synthetic access token must be reused"
    )

    monkeypatch.setattr(
        gmail_api,
        "GmailClient",
        Mock(return_value=gmail_client),
        raising=False,
    )

    monkeypatch.setattr(
        gmail_api,
        "GoogleTokenClient",
        Mock(return_value=token_client),
        raising=False,
    )

    context.sync_gmail_client = gmail_client
    context.sync_google_token_client = token_client

    return context


def synchronization_headers(issued):
    return {
        **cookie_headers(issued),
        "Origin": SYNC_ORIGIN,
        "X-CareerPilot-CSRF": "1",
    }


def synchronization_path(
    context,
    *,
    account_id=None,
):
    resolved_account_id = account_id if account_id is not None else context.account_id

    return f"/gmail/accounts/{resolved_account_id}/sync"


def submit_synchronization(
    context,
    *,
    payload=None,
    headers=None,
    account_id=None,
):
    return context.client.post(
        synchronization_path(
            context,
            account_id=account_id,
        ),
        headers=(synchronization_headers(context.issued) if headers is None else headers),
        json={} if payload is None else payload,
    )


def create_sync_message(
    context,
    *,
    message_id,
    thread_id,
):
    body_data = urlsafe_b64encode(SYNC_EMAIL_BODY.encode("utf-8")).decode("ascii")

    return GmailMessage(
        id=message_id,
        thread_id=thread_id,
        internal_date=context.content.received_at,
        label_ids=("INBOX",),
        snippet="Application received.",
        payload={
            "mimeType": "text/plain",
            "headers": [
                {
                    "name": "Subject",
                    "value": "Application received",
                },
                {
                    "name": "From",
                    "value": "Recruitment <careers@example.com>",
                },
            ],
            "body": {
                "data": body_data,
            },
        },
    )


def read_synchronized_email(
    context,
    message_id,
):
    cipher = create_gmail_content_cipher(context.encryption_key)

    with context.session_factory() as session:
        return GmailEmailRepository(
            session,
            cipher,
        ).get_by_message_id(
            user_id=context.user_id,
            account_id=context.account_id,
            message_id=message_id,
        )


def test_synchronization_api_persists_emails_and_counts_duplicates(
    synchronization_api_context,
):
    context = synchronization_api_context

    existing_message = create_sync_message(
        context,
        message_id=context.content.message_id,
        thread_id=context.content.thread_id,
    )

    new_message = create_sync_message(
        context,
        message_id="sync-api-new-message",
        thread_id="sync-api-new-thread",
    )

    context.sync_gmail_client.list_messages.return_value = GmailMessagePage(
        messages=(
            GmailMessageReference(
                id=existing_message.id,
                thread_id=existing_message.thread_id,
            ),
            GmailMessageReference(
                id=new_message.id,
                thread_id=new_message.thread_id,
            ),
            GmailMessageReference(
                id="sync-api-unavailable-message",
                thread_id="sync-api-unavailable-thread",
            ),
        ),
        next_page_token="next-sync-page",
        result_size_estimate=3,
    )

    context.sync_gmail_client.get_message.side_effect = [
        existing_message,
        new_message,
        GmailMessageNotFoundError("Synthetic unavailable message"),
    ]

    response = submit_synchronization(context)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "listed_count": 3,
        "created_count": 1,
        "duplicate_count": 1,
        "unavailable_count": 1,
        "next_page_token": "next-sync-page",
    }

    context.sync_gmail_client.list_messages.assert_called_once_with(
        access_token=SecretStr(SYNC_ACCESS_TOKEN),
        query=JOB_EMAIL_QUERY,
        page_token=None,
        max_results=25,
    )

    stored = read_synchronized_email(
        context,
        new_message.id,
    )

    assert stored is not None
    assert stored.content.body_text == SYNC_EMAIL_BODY

    original = read_synchronized_email(
        context,
        context.content.message_id,
    )

    assert original is not None
    assert original.content == context.content

    with context.session_factory() as session:
        record = session.get(
            GmailEmail,
            stored.id,
        )

        assert record is not None
        assert SYNC_EMAIL_BODY not in record.encrypted_content

    context.sync_google_token_client.refresh_access_token.assert_not_called()

    assert SYNC_ACCESS_TOKEN not in response.text
    assert SYNC_REFRESH_TOKEN not in response.text
    assert SYNC_EMAIL_BODY not in response.text
    assert new_message.id not in response.text
    assert context.ciphertext not in response.text


def test_synchronization_api_passes_requested_pagination(
    synchronization_api_context,
):
    context = synchronization_api_context

    response = submit_synchronization(
        context,
        payload={
            "page_size": 2,
            "page_token": "previous-sync-page",
        },
    )

    assert response.status_code == 200

    assert response.json() == {
        "listed_count": 0,
        "created_count": 0,
        "duplicate_count": 0,
        "unavailable_count": 0,
        "next_page_token": None,
    }

    context.sync_gmail_client.list_messages.assert_called_once_with(
        access_token=SecretStr(SYNC_ACCESS_TOKEN),
        query=JOB_EMAIL_QUERY,
        page_token="previous-sync-page",
        max_results=2,
    )


def test_synchronization_api_prevents_duplicate_storage(
    synchronization_api_context,
):
    context = synchronization_api_context

    message = create_sync_message(
        context,
        message_id="sync-api-repeat-message",
        thread_id="sync-api-repeat-thread",
    )

    context.sync_gmail_client.list_messages.return_value = GmailMessagePage(
        messages=(
            GmailMessageReference(
                id=message.id,
                thread_id=message.thread_id,
            ),
        ),
        next_page_token=None,
        result_size_estimate=1,
    )

    context.sync_gmail_client.get_message.return_value = message

    first = submit_synchronization(context)

    assert first.status_code == 200
    assert first.json()["created_count"] == 1

    original = read_synchronized_email(
        context,
        message.id,
    )

    second = submit_synchronization(context)

    assert second.status_code == 200
    assert second.json()["created_count"] == 0
    assert second.json()["duplicate_count"] == 1

    assert (
        read_synchronized_email(
            context,
            message.id,
        )
        == original
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_cookie",
        "invalid_cookie",
        "bearer_token",
    ],
)
def test_synchronization_api_requires_authentication(
    synchronization_api_context,
    scenario,
):
    context = synchronization_api_context

    authentication_headers = {
        "missing_cookie": {},
        "invalid_cookie": {
            "Cookie": f"{SESSION_COOKIE}=invalid-token",
        },
        "bearer_token": {
            "Authorization": (f"Bearer {context.issued.token.get_secret_value()}"),
        },
    }

    response = submit_synchronization(
        context,
        headers={
            "Origin": SYNC_ORIGIN,
            "X-CareerPilot-CSRF": "1",
            **authentication_headers[scenario],
        },
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"

    context.sync_gmail_client.list_messages.assert_not_called()


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": SYNC_ORIGIN},
        {"X-CareerPilot-CSRF": "1"},
        {
            "Origin": SYNC_ORIGIN,
            "X-CareerPilot-CSRF": "0",
        },
        {
            "Origin": "https://untrusted.example",
            "X-CareerPilot-CSRF": "1",
        },
    ],
)
def test_synchronization_api_rejects_invalid_csrf_protection(
    synchronization_api_context,
    headers,
):
    context = synchronization_api_context

    response = submit_synchronization(
        context,
        headers={
            **cookie_headers(context.issued),
            **headers,
        },
    )

    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"

    context.sync_gmail_client.list_messages.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"page_size": 0},
        {"page_size": 51},
        {"page_size": True},
        {"page_size": 1.5},
        {"page_size": "2"},
        {"page_size": None},
        {"page_token": ""},
        {"page_token": "   "},
        {"page_token": "a" * 4097},
        {"page_token": 123},
        {"query": "arbitrary-email-search"},
    ],
)
def test_synchronization_api_rejects_invalid_payload(
    synchronization_api_context,
    payload,
):
    context = synchronization_api_context

    response = submit_synchronization(
        context,
        payload=payload,
    )

    assert response.status_code == 422

    context.sync_gmail_client.list_messages.assert_not_called()


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "foreign_account",
        "missing_account",
    ],
)
def test_synchronization_api_rejects_unavailable_account(
    synchronization_api_context,
    scenario,
):
    context = synchronization_api_context

    arguments = {
        "wrong_user": {
            "headers": synchronization_headers(context.outsider_session),
        },
        "foreign_account": {
            "account_id": context.outsider_account_id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
    }

    response = submit_synchronization(
        context,
        **arguments[scenario],
    )

    assert response.status_code == 404
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Connected Gmail account not found",
    }

    context.sync_gmail_client.list_messages.assert_not_called()


def test_synchronization_api_requires_gmail_read_permission(
    synchronization_api_context,
):
    context = synchronization_api_context

    save_sync_credentials(
        context,
        scopes=[
            "https://www.googleapis.com/auth/gmail.send",
        ],
    )

    response = submit_synchronization(context)

    assert response.status_code == 403

    assert response.json() == {
        "detail": "Gmail read permission required",
    }

    assert response.headers["cache-control"] == "no-store"

    context.sync_gmail_client.list_messages.assert_not_called()


def test_synchronization_api_requires_account_reconnection(
    synchronization_api_context,
):
    context = synchronization_api_context

    response = submit_synchronization(
        context,
        account_id=context.secondary_account_id,
    )

    assert response.status_code == 409

    assert response.json() == {
        "detail": "Google account reconnection required",
    }

    assert response.headers["cache-control"] == "no-store"

    context.sync_gmail_client.list_messages.assert_not_called()


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_detail"),
    [
        (
            GmailAuthenticationError("Private provider authentication failure"),
            409,
            "Google account reconnection required",
        ),
        (
            GmailForbiddenError("Private provider permission failure"),
            403,
            "Gmail read permission required",
        ),
        (
            GmailQuotaError("Private provider quota failure"),
            429,
            "Gmail API quota limit reached",
        ),
        (
            GmailAPIError("Private upstream failure"),
            502,
            "Unable to communicate with Gmail",
        ),
    ],
)
def test_synchronization_api_maps_provider_errors(
    synchronization_api_context,
    error,
    expected_status,
    expected_detail,
):
    context = synchronization_api_context

    context.sync_gmail_client.list_messages.side_effect = error

    response = submit_synchronization(context)

    assert response.status_code == expected_status
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": expected_detail,
    }

    assert str(error) not in response.text


def test_synchronization_api_handles_disabled_google_oauth(
    synchronization_api_context,
):
    context = synchronization_api_context

    context.application.state.settings = create_sync_settings(
        context,
        google_client_id=None,
        google_client_secret=None,
        google_redirect_uri=None,
    )

    response = submit_synchronization(
        context,
        headers=review_headers(context.issued),
    )

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Google OAuth is not configured",
    }

    assert response.headers["cache-control"] == "no-store"

    context.sync_gmail_client.list_messages.assert_not_called()


def test_synchronization_api_handles_missing_encryption_key(
    synchronization_api_context,
):
    context = synchronization_api_context

    context.application.state.settings = create_sync_settings(
        context,
        email_encryption_key=None,
    )

    response = submit_synchronization(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    context.sync_gmail_client.list_messages.assert_not_called()


def test_synchronization_api_handles_database_failure(
    synchronization_api_context,
    monkeypatch,
):
    context = synchronization_api_context

    monkeypatch.setattr(
        ConnectedAccountRepository,
        "get_by_id",
        Mock(side_effect=SQLAlchemyError("Private account database failure")),
    )

    response = submit_synchronization(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private account database failure" not in response.text

    context.sync_gmail_client.list_messages.assert_not_called()


def test_synchronization_api_handles_sync_service_failure(
    synchronization_api_context,
    monkeypatch,
):
    context = synchronization_api_context

    monkeypatch.setattr(
        GmailSyncService,
        "sync_page",
        Mock(side_effect=GmailSyncError("Private synchronization failure")),
    )

    response = submit_synchronization(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private synchronization failure" not in response.text


def test_synchronization_api_handles_credential_service_failure(
    synchronization_api_context,
    monkeypatch,
):
    context = synchronization_api_context

    monkeypatch.setattr(
        GoogleCredentialService,
        "get_access_token",
        Mock(side_effect=GoogleCredentialError("Private credential service failure")),
    )

    response = submit_synchronization(context)

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private credential service failure" not in response.text

    context.sync_gmail_client.list_messages.assert_not_called()
