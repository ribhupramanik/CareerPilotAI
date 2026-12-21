import hashlib
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.main import create_app
from app.models.auth_session import AuthSession
from app.models.user import User
from app.repositories.auth_session import AuthSessionRepository
from app.repositories.user import UserRepository

TEST_ORIGIN = "http://testserver"
SESSION_COOKIE = "careerpilot_session"
PRODUCTION_SESSION_COOKIE = "__Host-careerpilot_session"

CSRF_HEADERS = {
    "Origin": TEST_ORIGIN,
    "X-CareerPilot-CSRF": "1",
}


@pytest.fixture
def auth_context(auth_session_connection):
    session_factory = sessionmaker(
        bind=auth_session_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    settings = Settings(
        _env_file=None,
        environment="test",
        database_url=None,
    )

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
        )


def issue_session(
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


def cookie_headers(
    issued,
    cookie_name=SESSION_COOKIE,
):
    return {
        "Cookie": (f"{cookie_name}={issued.token.get_secret_value()}"),
    }


def resolve_session(context, issued):
    with context.session_factory() as session:
        return AuthSessionRepository(session).get_user_id(
            token=issued.token.get_secret_value(),
        )


def test_me_returns_authenticated_user(auth_context):
    context = auth_context

    issued = issue_session(context)

    response = context.client.get(
        "/auth/me",
        headers=cookie_headers(issued),
    )

    assert response.status_code == 200

    assert response.json() == {
        "id": str(issued.user_id),
        "email": "candidate@example.com",
        "display_name": "Test Candidate",
    }

    assert response.headers["cache-control"] == "no-store"

    assert issued.token.get_secret_value() not in response.text


def test_me_requires_authentication(auth_context):
    response = auth_context.client.get("/auth/me")

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Authentication required",
    }

    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "token",
    ["invalid-token", "a" * 43],
)
def test_me_rejects_invalid_session_cookie(
    auth_context,
    token,
):
    response = auth_context.client.get(
        "/auth/me",
        headers={
            "Cookie": f"{SESSION_COOKIE}={token}",
        },
    )

    assert response.status_code == 401

    assert response.headers["cache-control"] == "no-store"


def test_me_rejects_expired_session(auth_context):
    context = auth_context

    issued = issue_session(context)

    token_digest = hashlib.sha256(issued.token.get_secret_value().encode("utf-8")).hexdigest()

    with context.session_factory() as session:
        record = session.get(
            AuthSession,
            token_digest,
        )

        assert record is not None

        record.expires_at = datetime.now(UTC) - timedelta(minutes=1)

        session.commit()

    response = context.client.get(
        "/auth/me",
        headers=cookie_headers(issued),
    )

    assert response.status_code == 401


def test_me_does_not_accept_bearer_token(auth_context):
    context = auth_context

    issued = issue_session(context)

    response = context.client.get(
        "/auth/me",
        headers={
            "Authorization": (f"Bearer {issued.token.get_secret_value()}"),
        },
    )

    assert response.status_code == 401


def test_logout_revokes_only_current_session(auth_context):
    context = auth_context

    first = issue_session(context)

    with context.session_factory() as session:
        second = AuthSessionRepository(session).create(
            user_id=first.user_id,
        )

        session.commit()

    response = context.client.post(
        "/auth/logout",
        headers={
            **CSRF_HEADERS,
            **cookie_headers(first),
        },
    )

    assert response.status_code == 204
    assert response.content == b""

    assert response.headers["cache-control"] == "no-store"

    set_cookie = response.headers["set-cookie"].lower()

    assert f"{SESSION_COOKIE}=" in set_cookie
    assert "max-age=0" in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "path=/" in set_cookie

    assert resolve_session(context, first) is None

    assert (
        resolve_session(
            context,
            second,
        )
        == second.user_id
    )

    response = context.client.get(
        "/auth/me",
        headers=cookie_headers(first),
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "token",
    [None, "a" * 43],
)
def test_logout_is_idempotent(
    auth_context,
    token,
):
    headers = dict(CSRF_HEADERS)

    if token is not None:
        headers["Cookie"] = f"{SESSION_COOKIE}={token}"

    response = auth_context.client.post(
        "/auth/logout",
        headers=headers,
    )

    assert response.status_code == 204
    assert response.content == b""

    assert "max-age=0" in response.headers["set-cookie"].lower()


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": TEST_ORIGIN},
        {
            "Origin": TEST_ORIGIN,
            "X-CareerPilot-CSRF": "0",
        },
        {"X-CareerPilot-CSRF": "1"},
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
def test_logout_rejects_invalid_csrf_protection(
    auth_context,
    headers,
):
    context = auth_context

    issued = issue_session(context)

    response = context.client.post(
        "/auth/logout",
        headers={
            **headers,
            **cookie_headers(issued),
        },
    )

    assert response.status_code == 403
    assert "set-cookie" not in response.headers

    assert (
        resolve_session(
            context,
            issued,
        )
        == issued.user_id
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/auth/me"),
        ("POST", "/auth/logout"),
    ],
)
def test_auth_endpoint_reports_unavailable_database(
    auth_context,
    method,
    path,
):
    context = auth_context

    issued = issue_session(context)

    context.application.state.session_factory = None

    response = context.client.request(
        method,
        path,
        headers={
            **CSRF_HEADERS,
            **cookie_headers(issued),
        },
    )

    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert "set-cookie" not in response.headers


def test_production_logout_clears_secure_session_cookie(
    auth_context,
):
    context = auth_context

    issued = issue_session(context)

    settings = Settings(
        _env_file=None,
        environment="production",
        database_url=None,
    )

    application = create_app(settings)

    origin = "https://careerpilot.example.com"

    with TestClient(
        application,
        base_url=origin,
    ) as client:
        application.state.session_factory = context.session_factory

        response = client.post(
            "/auth/logout",
            headers={
                "Origin": origin,
                "X-CareerPilot-CSRF": "1",
                **cookie_headers(
                    issued,
                    PRODUCTION_SESSION_COOKIE,
                ),
            },
        )

    assert response.status_code == 204

    set_cookie = response.headers["set-cookie"].lower()

    assert f"{PRODUCTION_SESSION_COOKIE.lower()}=" in set_cookie

    assert "secure" in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "path=/" in set_cookie
    assert "domain=" not in set_cookie
    assert "max-age=0" in set_cookie

    assert (
        resolve_session(
            context,
            issued,
        )
        is None
    )


def test_me_rejects_session_when_user_no_longer_exists(
    auth_context,
    monkeypatch,
):
    context = auth_context

    issued = issue_session(context)

    monkeypatch.setattr(
        UserRepository,
        "get_by_id",
        lambda _self, _user_id: None,
    )

    response = context.client.get(
        "/auth/me",
        headers=cookie_headers(issued),
    )

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Authentication required",
    }

    assert response.headers["cache-control"] == "no-store"
