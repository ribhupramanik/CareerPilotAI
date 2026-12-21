import base64
import hashlib
import re
from datetime import datetime
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.auth.google_oauth import (
    PURPOSE_SCOPES,
    GoogleOAuthPurpose,
)
from app.core.config import Settings
from app.core.encryption import create_token_cipher
from app.main import create_app
from app.models import OAuthTransaction, User
from app.repositories.auth_session import AuthSessionRepository
from app.repositories.oauth_transaction import (
    OAuthTransactionError,
    OAuthTransactionRepository,
)

TEST_ORIGIN = "http://127.0.0.1:8000"
SESSION_COOKIE = "careerpilot_session"
BROWSER_COOKIE = "careerpilot_oauth_browser"
PRODUCTION_BROWSER_COOKIE = "__Host-careerpilot_oauth_browser"

CSRF_HEADERS = {
    "Origin": TEST_ORIGIN,
    "X-CareerPilot-CSRF": "1",
}


def make_settings(
    *,
    environment="test",
    origin=TEST_ORIGIN,
    enabled=True,
):
    values = {}

    if enabled:
        values = {
            "google_client_id": "test-google-client-id",
            "google_client_secret": SecretStr("test-google-client-secret"),
            "google_redirect_uri": (f"{origin}/auth/google/callback"),
            "token_encryption_key": SecretStr(Fernet.generate_key().decode("ascii")),
        }

    return Settings(
        _env_file=None,
        environment=environment,
        database_url=None,
        **values,
    )


@pytest.fixture
def authorization_context(auth_session_connection):
    session_factory = sessionmaker(
        bind=auth_session_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    settings = make_settings()

    application = create_app(settings)

    with TestClient(
        application,
        base_url=TEST_ORIGIN,
    ) as client:
        application.state.session_factory = session_factory

        yield SimpleNamespace(
            application=application,
            client=client,
            session_factory=session_factory,
            settings=settings,
        )


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def start_authorization(
    context,
    purpose,
    *,
    cookies=None,
):
    headers = dict(CSRF_HEADERS)

    if cookies:
        headers["Cookie"] = cookies

    return context.client.post(
        "/auth/google/start",
        json={"purpose": purpose},
        headers=headers,
    )


def read_browser_cookie(
    response,
    cookie_name=BROWSER_COOKIE,
):
    cookies = SimpleCookie()

    cookies.load(response.headers["set-cookie"])

    return cookies[cookie_name]


def authorization_parameters(response):
    return parse_qs(urlsplit(response.json()["authorization_url"]).query)


def get_transaction(context, state):
    with context.session_factory() as session:
        return session.get(
            OAuthTransaction,
            digest(state),
        )


def get_transaction_digests(context):
    with context.session_factory() as session:
        return set(session.scalars(select(OAuthTransaction.state_digest)).all())


def issue_user_session(context):
    with context.session_factory() as session:
        user = User(
            email="candidate@example.com",
            display_name="Test Candidate",
        )

        session.add(user)
        session.flush()

        issued = AuthSessionRepository(session).create(
            user_id=user.id,
        )

        session.commit()

        return issued


def session_cookie_header(issued):
    return f"{SESSION_COOKIE}={issued.token.get_secret_value()}"


def test_start_creates_browser_bound_sign_in_transaction(
    authorization_context,
):
    context = authorization_context

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
    )

    assert response.status_code == 200

    assert response.headers["cache-control"] == "no-store"

    payload = response.json()

    assert set(payload) == {
        "authorization_url",
        "expires_at",
    }

    authorization_url = urlsplit(payload["authorization_url"])

    assert authorization_url.scheme == "https"
    assert authorization_url.netloc == "accounts.google.com"
    assert authorization_url.path == "/o/oauth2/v2/auth"

    parameters = authorization_parameters(response)

    state = parameters["state"][0]
    nonce = parameters["nonce"][0]

    assert parameters["code_challenge_method"] == ["S256"]
    assert parameters["access_type"] == ["online"]

    assert parameters["scope"][0].split() == list(PURPOSE_SCOPES[GoogleOAuthPurpose.SIGN_IN])

    cookie = read_browser_cookie(response)

    assert re.fullmatch(
        r"[A-Za-z0-9_-]{43}",
        cookie.value,
    )

    assert cookie["httponly"]
    assert cookie["samesite"].lower() == "lax"
    assert cookie["path"] == "/"
    assert cookie["max-age"] == "600"
    assert not cookie["secure"]

    transaction = get_transaction(
        context,
        state,
    )

    assert transaction is not None
    assert transaction.initiating_user_id is None
    assert transaction.purpose == "sign_in"

    assert transaction.browser_session_digest == digest(cookie.value)

    assert transaction.nonce_digest == digest(nonce)

    assert transaction.expires_at == datetime.fromisoformat(payload["expires_at"])

    with context.session_factory() as session:
        repository = OAuthTransactionRepository(
            session,
            create_token_cipher(context.settings.token_encryption_key),
        )

        consumed = repository.consume(
            state=state,
            browser_session_id=cookie.value,
        )

        assert consumed is not None

        verifier = consumed.code_verifier.get_secret_value()

        expected_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
            .decode("ascii")
            .rstrip("=")
        )

        assert parameters["code_challenge"][0] == expected_challenge

        assert verifier not in response.text

    assert cookie.value not in response.text

    assert "test-google-client-secret" not in response.text


def test_start_reuses_existing_browser_binding(
    authorization_context,
):
    context = authorization_context

    first = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
    )

    browser_cookie = read_browser_cookie(first)

    second = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
        cookies=(f"{BROWSER_COOKIE}={browser_cookie.value}"),
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert read_browser_cookie(second).value == browser_cookie.value

    first_state = authorization_parameters(first)["state"][0]
    second_state = authorization_parameters(second)["state"][0]

    assert first_state != second_state

    assert get_transaction_digests(context) == {
        digest(first_state),
        digest(second_state),
    }


@pytest.mark.parametrize(
    "invalid_cookie",
    ["invalid-browser-token", "!" * 43],
)
def test_start_replaces_invalid_browser_cookie(
    authorization_context,
    invalid_cookie,
):
    context = authorization_context

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
        cookies=f"{BROWSER_COOKIE}={invalid_cookie}",
    )

    assert response.status_code == 200

    cookie = read_browser_cookie(response)

    assert cookie.value != invalid_cookie

    assert re.fullmatch(
        r"[A-Za-z0-9_-]{43}",
        cookie.value,
    )


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_start_creates_authenticated_integration_transaction(
    authorization_context,
    purpose,
):
    context = authorization_context

    issued = issue_user_session(context)

    response = start_authorization(
        context,
        purpose,
        cookies=session_cookie_header(issued),
    )

    assert response.status_code == 200

    parameters = authorization_parameters(response)

    assert parameters["access_type"] == ["offline"]
    assert parameters["include_granted_scopes"] == ["true"]

    assert parameters["scope"][0].split() == list(PURPOSE_SCOPES[purpose])

    transaction = get_transaction(
        context,
        parameters["state"][0],
    )

    assert transaction is not None

    assert transaction.purpose == purpose.value

    assert transaction.initiating_user_id == issued.user_id

    assert transaction.browser_session_digest == digest(read_browser_cookie(response).value)


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_start_requires_authentication_for_integrations(
    authorization_context,
    purpose,
):
    context = authorization_context

    response = start_authorization(
        context,
        purpose,
    )

    assert response.status_code == 401
    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()


def test_start_rejects_sign_in_for_authenticated_user(
    authorization_context,
):
    context = authorization_context

    issued = issue_user_session(context)

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
        cookies=session_cookie_header(issued),
    )

    assert response.status_code == 409

    assert get_transaction_digests(context) == set()


def test_start_allows_sign_in_with_stale_session_cookie(
    authorization_context,
):
    context = authorization_context

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
        cookies=f"{SESSION_COOKIE}={'a' * 43}",
    )

    assert response.status_code == 200

    assert len(get_transaction_digests(context)) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"purpose": "unsupported-purpose"},
        {
            "purpose": "sign_in",
            "initiating_user_id": ("00000000-0000-0000-0000-000000000001"),
        },
    ],
)
def test_start_rejects_invalid_authorization_payload(
    authorization_context,
    payload,
):
    context = authorization_context

    response = context.client.post(
        "/auth/google/start",
        json=payload,
        headers=CSRF_HEADERS,
    )

    assert response.status_code == 422

    assert get_transaction_digests(context) == set()


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": TEST_ORIGIN},
        {
            "Origin": "https://untrusted.example",
            "X-CareerPilot-CSRF": "1",
        },
        {
            "Host": "untrusted.example",
            "Origin": "http://untrusted.example",
            "X-CareerPilot-CSRF": "1",
        },
    ],
)
def test_start_rejects_invalid_csrf_protection(
    authorization_context,
    headers,
):
    context = authorization_context

    response = context.client.post(
        "/auth/google/start",
        json={"purpose": "sign_in"},
        headers=headers,
    )

    assert response.status_code == 403

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()


def test_start_reports_disabled_google_oauth(
    authorization_context,
):
    context = authorization_context

    context.application.state.settings = make_settings(
        enabled=False,
    )

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
    )

    assert response.status_code == 503

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()


def test_start_reports_unavailable_database(
    authorization_context,
):
    context = authorization_context

    context.application.state.session_factory = None

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
    )

    assert response.status_code == 503

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()


def test_start_handles_transaction_persistence_failure(
    authorization_context,
    monkeypatch,
):
    context = authorization_context

    monkeypatch.setattr(
        OAuthTransactionRepository,
        "create",
        Mock(side_effect=OAuthTransactionError("sensitive-test-detail")),
    )

    response = start_authorization(
        context,
        GoogleOAuthPurpose.SIGN_IN,
    )

    assert response.status_code == 503

    assert "sensitive-test-detail" not in response.text
    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()


def test_production_start_sets_secure_browser_cookie(
    authorization_context,
):
    context = authorization_context

    origin = "https://careerpilot.example.com"

    settings = make_settings(
        environment="production",
        origin=origin,
    )

    application = create_app(settings)

    with TestClient(
        application,
        base_url=origin,
    ) as client:
        application.state.session_factory = context.session_factory

        response = client.post(
            "/auth/google/start",
            json={"purpose": "sign_in"},
            headers={
                "Origin": origin,
                "X-CareerPilot-CSRF": "1",
            },
        )

    assert response.status_code == 200

    cookie = read_browser_cookie(
        response,
        PRODUCTION_BROWSER_COOKIE,
    )

    assert cookie["secure"]
    assert cookie["httponly"]
    assert cookie["samesite"].lower() == "lax"
    assert cookie["path"] == "/"
    assert cookie["max-age"] == "600"
    assert not cookie["domain"]
