from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.oauth_encryption import OAuthTokenCipher
from app.main import create_app
from app.models.login_identity import LoginIdentity
from app.models.oauth_credential import OAuthCredential
from app.repositories.auth_session import AuthSessionRepository
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.user import UserRepository

TEST_ORIGIN = "http://testserver"
SESSION_COOKIE = "careerpilot_session"

GMAIL_READ_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
CALENDAR_EVENTS_SCOPE = "https://www.googleapis.com/auth/calendar.events"


@pytest.fixture
def gmail_accounts_context(auth_session_connection):
    session_factory = sessionmaker(
        bind=auth_session_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
        token_encryption_key=None,
        email_encryption_key=None,
    )

    with session_factory() as session:
        users = UserRepository(session)

        owner = users.create(
            email="accounts-owner@example.com",
            display_name="Accounts Owner",
        )

        outsider = users.create(
            email="accounts-outsider@example.com",
            display_name="Outsider",
        )

        issued = AuthSessionRepository(session).create(
            user_id=owner.id,
        )

        context = SimpleNamespace(
            session_factory=session_factory,
            user_id=owner.id,
            outsider_id=outsider.id,
            issued=issued,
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


def cookie_headers(context):
    return {
        "Cookie": (f"{SESSION_COOKIE}={context.issued.token.get_secret_value()}"),
    }


def create_account(
    context,
    *,
    email,
    provider_subject,
    login_identity=False,
    scopes=None,
    user_id=None,
):
    with context.session_factory() as session:
        account = ConnectedAccountRepository(session).create(
            user_id=(user_id if user_id is not None else context.user_id),
            provider="google",
            provider_subject=provider_subject,
            email=email,
        )

        if login_identity:
            session.add(
                LoginIdentity(
                    connected_account_id=account.id,
                )
            )

        if scopes is not None:
            session.add(
                OAuthCredential(
                    connected_account_id=account.id,
                    encrypted_access_token=("private-encrypted-access-token"),
                    encrypted_refresh_token=("private-encrypted-refresh-token"),
                    expires_at=(datetime.now(UTC) - timedelta(minutes=10)),
                    granted_scopes=list(scopes),
                )
            )

        account_id = account.id

        session.commit()

        return account_id


def test_accounts_returns_owned_accounts_and_permissions(
    gmail_accounts_context,
    monkeypatch,
):
    context = gmail_accounts_context

    complete_id = create_account(
        context,
        email="complete@example.com",
        provider_subject="private-complete-subject",
        login_identity=True,
        scopes=[
            "openid",
            "email",
            GMAIL_READ_SCOPE,
            GMAIL_SEND_SCOPE,
            CALENDAR_EVENTS_SCOPE,
        ],
    )

    login_id = create_account(
        context,
        email="login@example.com",
        provider_subject="private-login-subject",
        login_identity=True,
    )

    read_id = create_account(
        context,
        email="read@example.com",
        provider_subject="private-read-subject",
        scopes=[
            "openid",
            "email",
            GMAIL_READ_SCOPE,
        ],
    )

    calendar_id = create_account(
        context,
        email="calendar@example.com",
        provider_subject="private-calendar-subject",
        scopes=[
            "openid",
            "email",
            CALENDAR_EVENTS_SCOPE,
        ],
    )

    create_account(
        context,
        email="outsider@example.com",
        provider_subject="private-outsider-subject",
        login_identity=True,
        scopes=[GMAIL_READ_SCOPE],
        user_id=context.outsider_id,
    )

    decrypt = Mock(side_effect=AssertionError("Account listing must not decrypt OAuth tokens"))

    monkeypatch.setattr(
        OAuthTokenCipher,
        "decrypt",
        decrypt,
    )

    response = context.client.get(
        "/gmail/accounts",
        headers=cookie_headers(context),
    )

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == [
        {
            "id": str(calendar_id),
            "email": "calendar@example.com",
            "provider": "google",
            "is_login_identity": False,
            "granted_permissions": [
                "calendar_events",
            ],
        },
        {
            "id": str(complete_id),
            "email": "complete@example.com",
            "provider": "google",
            "is_login_identity": True,
            "granted_permissions": [
                "gmail_read",
                "gmail_send",
                "calendar_events",
            ],
        },
        {
            "id": str(login_id),
            "email": "login@example.com",
            "provider": "google",
            "is_login_identity": True,
            "granted_permissions": [],
        },
        {
            "id": str(read_id),
            "email": "read@example.com",
            "provider": "google",
            "is_login_identity": False,
            "granted_permissions": [
                "gmail_read",
            ],
        },
    ]

    decrypt.assert_not_called()

    assert "private-encrypted-access-token" not in response.text
    assert "private-encrypted-refresh-token" not in response.text

    assert "private-complete-subject" not in response.text
    assert "private-login-subject" not in response.text
    assert "private-read-subject" not in response.text
    assert "private-calendar-subject" not in response.text

    assert "outsider@example.com" not in response.text

    assert context.issued.token.get_secret_value() not in response.text


def test_accounts_returns_empty_list_for_user_without_accounts(
    gmail_accounts_context,
):
    context = gmail_accounts_context

    response = context.client.get(
        "/gmail/accounts",
        headers=cookie_headers(context),
    )

    assert response.status_code == 200
    assert response.json() == []
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("scopes", "expected_permissions"),
    [
        (None, []),
        (["openid", "email", "profile"], []),
        ([GMAIL_READ_SCOPE], ["gmail_read"]),
        ([GMAIL_SEND_SCOPE], ["gmail_send"]),
        ([CALENDAR_EVENTS_SCOPE], ["calendar_events"]),
        (
            [
                CALENDAR_EVENTS_SCOPE,
                GMAIL_SEND_SCOPE,
                GMAIL_READ_SCOPE,
            ],
            [
                "gmail_read",
                "gmail_send",
                "calendar_events",
            ],
        ),
        (
            [
                "https://www.googleapis.com/auth/drive.readonly",
                "https://www.googleapis.com/auth/gmail.modify",
            ],
            [],
        ),
    ],
)
def test_accounts_reports_supported_granted_permissions(
    gmail_accounts_context,
    scopes,
    expected_permissions,
):
    context = gmail_accounts_context

    account_id = create_account(
        context,
        email="permission-test@example.com",
        provider_subject="permission-test-subject",
        scopes=scopes,
    )

    response = context.client.get(
        "/gmail/accounts",
        headers=cookie_headers(context),
    )

    assert response.status_code == 200

    assert response.json() == [
        {
            "id": str(account_id),
            "email": "permission-test@example.com",
            "provider": "google",
            "is_login_identity": False,
            "granted_permissions": expected_permissions,
        },
    ]


@pytest.mark.parametrize(
    "scenario",
    [
        "missing_cookie",
        "invalid_cookie",
        "unknown_cookie",
        "bearer_token",
    ],
)
def test_accounts_requires_authentication(
    gmail_accounts_context,
    scenario,
):
    context = gmail_accounts_context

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
        "/gmail/accounts",
        headers=headers[scenario],
    )

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Authentication required",
    }


def test_accounts_handles_unavailable_database(
    gmail_accounts_context,
):
    context = gmail_accounts_context

    context.application.state.session_factory = None

    response = context.client.get(
        "/gmail/accounts",
        headers=cookie_headers(context),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"


def test_accounts_handles_repository_database_failure(
    gmail_accounts_context,
    monkeypatch,
):
    context = gmail_accounts_context

    monkeypatch.setattr(
        ConnectedAccountRepository,
        "list_google_accounts",
        Mock(side_effect=SQLAlchemyError("Private account database failure")),
        raising=False,
    )

    response = context.client.get(
        "/gmail/accounts",
        headers=cookie_headers(context),
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"

    assert "Private account database failure" not in response.text
