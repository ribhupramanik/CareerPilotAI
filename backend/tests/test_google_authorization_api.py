import base64
import hashlib
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.auth.google_identity import (
    GoogleIdentity,
    GoogleIdentityVerifier,
)
from app.auth.google_oauth import (
    PURPOSE_SCOPES,
    GoogleOAuthPurpose,
)
from app.auth.google_token_client import (
    GoogleTokenClient,
    GoogleTokenExchangeError,
    GoogleTokenResponse,
)
from app.core.config import Settings
from app.core.encryption import create_token_cipher
from app.main import create_app
from app.models import (
    AuthSession,
    OAuthCredential,
    OAuthTransaction,
    User,
)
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


def issue_user_session(
    context,
    email="candidate@example.com",
):
    with context.session_factory() as session:
        user = User(
            email=email,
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


CALLBACK_PATH = "/auth/google/callback"
TEST_CODE = "test-google-authorization-code"


@pytest.fixture
def callback_context(
    authorization_context,
    monkeypatch,
):
    context = authorization_context

    context.tokens = GoogleTokenResponse(
        access_token=SecretStr("test-access-token"),
        refresh_token=SecretStr("test-refresh-token"),
        id_token=SecretStr("test-id-token"),
        token_type="Bearer",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        refresh_token_expires_at=None,
        granted_scopes=("openid", "email", "profile"),
    )

    context.identity = GoogleIdentity(
        subject="verified-google-subject",
        email="verified@example.com",
        display_name="Verified Candidate",
    )

    context.token_client = Mock(spec=GoogleTokenClient)

    context.token_client.exchange_code.return_value = context.tokens

    context.identity_verifier = Mock(spec=GoogleIdentityVerifier)

    context.identity_verifier.verify.return_value = context.identity

    monkeypatch.setattr(
        "app.api.auth.GoogleTokenClient",
        Mock(return_value=context.token_client),
        raising=False,
    )

    monkeypatch.setattr(
        "app.api.auth.GoogleIdentityVerifier",
        Mock(return_value=context.identity_verifier),
        raising=False,
    )

    return context


def start_callback_flow(
    context,
    purpose=GoogleOAuthPurpose.SIGN_IN,
    *,
    issued=None,
):
    response = start_authorization(
        context,
        purpose,
        cookies=(session_cookie_header(issued) if issued is not None else None),
    )

    assert response.status_code == 200

    state = authorization_parameters(response)["state"][0]

    browser_session_id = read_browser_cookie(response).value

    return state, browser_session_id


def call_callback(
    context,
    state,
    browser_session_id,
    *,
    issued=None,
    parameters=None,
):
    context.client.cookies.clear()

    cookies = []

    if browser_session_id is not None:
        cookies.append(f"{BROWSER_COOKIE}={browser_session_id}")

    if issued is not None:
        cookies.append(session_cookie_header(issued))

    headers = {}

    if cookies:
        headers["Cookie"] = "; ".join(cookies)

    if parameters is None:
        parameters = {
            "state": state,
            "code": TEST_CODE,
        }

    return context.client.get(
        CALLBACK_PATH,
        params=parameters,
        headers=headers,
        follow_redirects=False,
    )


def assert_callback_redirect(response, outcome):
    assert response.status_code == 303

    assert response.headers["location"] == f"/?auth={outcome}"

    assert response.headers["cache-control"] == "no-store"

    assert response.headers["referrer-policy"] == "no-referrer"


def count_callback_records(context, model):
    with context.session_factory() as session:
        return session.scalar(select(func.count()).select_from(model))


def test_callback_signs_in_user_and_issues_session(
    callback_context,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    response = call_callback(
        context,
        state,
        browser_session_id,
    )

    assert_callback_redirect(response, "success")

    cookie = read_browser_cookie(
        response,
        SESSION_COOKIE,
    )

    assert re.fullmatch(
        r"[A-Za-z0-9_-]{43}",
        cookie.value,
    )

    assert cookie["httponly"]
    assert cookie["samesite"].lower() == "lax"
    assert cookie["path"] == "/"
    assert cookie["max-age"] == "86400"
    assert not cookie["secure"]

    assert get_transaction_digests(context) == set()

    with context.session_factory() as session:
        record = session.get(
            AuthSession,
            digest(cookie.value),
        )

        assert record is not None

        user = session.get(
            User,
            record.user_id,
        )

        assert user.email == context.identity.email

        user_id = user.id

    me_response = context.client.get(
        "/auth/me",
        headers={
            "Cookie": f"{SESSION_COOKIE}={cookie.value}",
        },
    )

    assert me_response.status_code == 200

    assert me_response.json() == {
        "id": str(user_id),
        "email": context.identity.email,
        "display_name": context.identity.display_name,
    }

    assert count_callback_records(context, User) == 1

    assert (
        count_callback_records(
            context,
            AuthSession,
        )
        == 1
    )

    assert (
        count_callback_records(
            context,
            OAuthCredential,
        )
        == 0
    )

    context.token_client.exchange_code.assert_called_once()

    assert context.token_client.exchange_code.call_args.kwargs["code"] == SecretStr(TEST_CODE)

    context.identity_verifier.verify.assert_called_once()

    assert TEST_CODE not in response.headers["location"]
    assert state not in response.headers["location"]


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_callback_completes_integration_without_new_session(
    callback_context,
    purpose,
):
    context = callback_context

    issued = issue_user_session(context)

    context.token_client.exchange_code.return_value = replace(
        context.tokens,
        granted_scopes=PURPOSE_SCOPES[purpose],
    )

    state, browser_session_id = start_callback_flow(
        context,
        purpose,
        issued=issued,
    )

    response = call_callback(
        context,
        state,
        browser_session_id,
        issued=issued,
    )

    assert_callback_redirect(response, "success")

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()

    assert count_callback_records(context, User) == 1

    assert (
        count_callback_records(
            context,
            AuthSession,
        )
        == 1
    )

    assert (
        count_callback_records(
            context,
            OAuthCredential,
        )
        == 1
    )

    with context.session_factory() as session:
        user_id = AuthSessionRepository(session).get_user_id(
            token=issued.token.get_secret_value(),
        )

        assert user_id == issued.user_id


@pytest.mark.parametrize(
    "invalid_binding",
    [
        "missing_browser",
        "different_browser",
        "different_state",
        "malformed_state",
    ],
)
def test_callback_rejects_invalid_binding(
    callback_context,
    invalid_binding,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    callback_state = state
    callback_browser = browser_session_id

    if invalid_binding == "missing_browser":
        callback_browser = None

    elif invalid_binding == "different_browser":
        callback_browser = "a" * 43

    elif invalid_binding == "different_state":
        callback_state = "b" * 43

    else:
        callback_state = "invalid-state"

    response = call_callback(
        context,
        callback_state,
        callback_browser,
    )

    assert_callback_redirect(response, "failed")

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == {
        digest(state),
    }

    context.token_client.exchange_code.assert_not_called()
    context.identity_verifier.verify.assert_not_called()


def test_callback_prevents_replay(
    callback_context,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    first = call_callback(
        context,
        state,
        browser_session_id,
    )

    assert_callback_redirect(first, "success")

    replay = call_callback(
        context,
        state,
        browser_session_id,
    )

    assert_callback_redirect(replay, "failed")

    assert "set-cookie" not in replay.headers

    context.token_client.exchange_code.assert_called_once()

    assert (
        count_callback_records(
            context,
            AuthSession,
        )
        == 1
    )


@pytest.mark.parametrize(
    "binding",
    ["missing_user", "different_user"],
)
def test_callback_rejects_incorrect_integration_user(
    callback_context,
    binding,
):
    context = callback_context

    owner = issue_user_session(context)

    state, browser_session_id = start_callback_flow(
        context,
        GoogleOAuthPurpose.GMAIL_READ,
        issued=owner,
    )

    callback_user = None

    if binding == "different_user":
        callback_user = issue_user_session(
            context,
            email="another-user@example.com",
        )

    response = call_callback(
        context,
        state,
        browser_session_id,
        issued=callback_user,
    )

    assert_callback_redirect(response, "failed")

    assert get_transaction_digests(context) == {
        digest(state),
    }

    context.token_client.exchange_code.assert_not_called()

    assert (
        count_callback_records(
            context,
            OAuthCredential,
        )
        == 0
    )


@pytest.mark.parametrize(
    ("provider_error", "outcome"),
    [
        ("access_denied", "cancelled"),
        ("server_error", "failed"),
    ],
)
def test_callback_consumes_valid_provider_error(
    callback_context,
    provider_error,
    outcome,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    response = call_callback(
        context,
        state,
        browser_session_id,
        parameters={
            "state": state,
            "error": provider_error,
            "error_description": "sensitive-provider-detail",
        },
    )

    assert_callback_redirect(response, outcome)

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()

    context.token_client.exchange_code.assert_not_called()
    context.identity_verifier.verify.assert_not_called()

    assert "sensitive-provider-detail" not in response.headers["location"]

    assert (
        count_callback_records(
            context,
            AuthSession,
        )
        == 0
    )


@pytest.mark.parametrize(
    "query",
    [
        [
            ("code", TEST_CODE),
        ],
        [
            ("state", "STATE"),
            ("state", "STATE"),
            ("code", TEST_CODE),
        ],
        [
            ("state", "STATE"),
        ],
        [
            ("state", "STATE"),
            ("code", TEST_CODE),
            ("error", "access_denied"),
        ],
        [
            ("state", "STATE"),
            ("code", TEST_CODE),
            ("code", "another-code"),
        ],
        [
            ("state", "STATE"),
            ("code", ""),
        ],
        [
            ("state", "STATE"),
            ("code", "   "),
        ],
        [
            ("state", "STATE"),
            ("code", "x" * 4097),
        ],
        [
            ("state", "STATE"),
            ("error", "access_denied"),
            ("error", "server_error"),
        ],
        [
            ("state", "STATE"),
            ("error", ""),
        ],
    ],
)
def test_callback_rejects_malformed_query_parameters(
    callback_context,
    query,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    parameters = [(key, state if value == "STATE" else value) for key, value in query]

    response = call_callback(
        context,
        state,
        browser_session_id,
        parameters=parameters,
    )

    assert_callback_redirect(response, "failed")

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == {
        digest(state),
    }

    context.token_client.exchange_code.assert_not_called()


def test_callback_handles_token_exchange_failure(
    callback_context,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    context.token_client.exchange_code.side_effect = GoogleTokenExchangeError(
        "sensitive-test-detail"
    )

    response = call_callback(
        context,
        state,
        browser_session_id,
    )

    assert_callback_redirect(response, "failed")

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()

    assert count_callback_records(context, User) == 0

    assert (
        count_callback_records(
            context,
            AuthSession,
        )
        == 0
    )


def test_callback_does_not_issue_cookie_when_session_creation_fails(
    callback_context,
    monkeypatch,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    monkeypatch.setattr(
        AuthSessionRepository,
        "create",
        Mock(side_effect=SQLAlchemyError("sensitive-test-detail")),
    )

    response = call_callback(
        context,
        state,
        browser_session_id,
    )

    assert_callback_redirect(response, "failed")

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == set()

    assert count_callback_records(context, User) == 1

    assert (
        count_callback_records(
            context,
            AuthSession,
        )
        == 0
    )


@pytest.mark.parametrize(
    "unavailable_service",
    ["google_oauth", "database"],
)
def test_callback_handles_unavailable_services(
    callback_context,
    unavailable_service,
):
    context = callback_context

    state, browser_session_id = start_callback_flow(context)

    if unavailable_service == "google_oauth":
        context.application.state.settings = make_settings(
            enabled=False,
        )

    else:
        context.application.state.session_factory = None

    response = call_callback(
        context,
        state,
        browser_session_id,
    )

    assert_callback_redirect(response, "failed")

    assert "set-cookie" not in response.headers

    assert get_transaction_digests(context) == {
        digest(state),
    }

    context.token_client.exchange_code.assert_not_called()


def test_production_callback_issues_secure_auth_session(
    callback_context,
):
    context = callback_context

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

        start_response = client.post(
            "/auth/google/start",
            json={"purpose": "sign_in"},
            headers={
                "Origin": origin,
                "X-CareerPilot-CSRF": "1",
            },
        )

        assert start_response.status_code == 200

        state = authorization_parameters(start_response)["state"][0]

        browser_cookie = read_browser_cookie(
            start_response,
            PRODUCTION_BROWSER_COOKIE,
        )

        response = client.get(
            CALLBACK_PATH,
            params={
                "state": state,
                "code": TEST_CODE,
            },
            headers={
                "Cookie": (f"{PRODUCTION_BROWSER_COOKIE}={browser_cookie.value}"),
            },
            follow_redirects=False,
        )

    assert_callback_redirect(response, "success")

    cookie = read_browser_cookie(
        response,
        "__Host-careerpilot_session",
    )

    assert cookie["secure"]
    assert cookie["httponly"]
    assert cookie["samesite"].lower() == "lax"
    assert cookie["path"] == "/"
    assert cookie["max-age"] == "86400"
    assert not cookie["domain"]
