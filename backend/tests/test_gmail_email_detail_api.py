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

from app.core.config import Settings
from app.gmail.classification import EmailCategory
from app.gmail.content import GmailEmailContent
from app.gmail.encryption import (
    GmailContentCipher,
    create_gmail_content_cipher,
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
