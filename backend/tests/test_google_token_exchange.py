from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.auth.google_token_client import (
    GoogleTokenClient,
    GoogleTokenExchangeError,
)
from app.core.config import Settings

TOKEN_URL = "https://oauth2.googleapis.com/token"
CLIENT_ID = "test-google-client-id"
CLIENT_SECRET = "test-google-client-secret"
REDIRECT_URI = "http://127.0.0.1:8000/auth/google/callback"
AUTHORIZATION_CODE = SecretStr("test-authorization-code")
CODE_VERIFIER = SecretStr("v" * 64)


@pytest.fixture
def google_settings():
    return Settings(
        _env_file=None,
        environment="test",
        google_client_id=CLIENT_ID,
        google_client_secret=SecretStr(CLIENT_SECRET),
        google_redirect_uri=REDIRECT_URI,
        token_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
    )


@pytest.fixture
def token_payload():
    return {
        "access_token": "sample-access-token",
        "refresh_token": "sample-refresh-token",
        "id_token": "sample-id-token",
        "token_type": "Bearer",
        "expires_in": 3600,
        "refresh_token_expires_in": 86400,
        "scope": (
            "openid "
            "https://www.googleapis.com/auth/userinfo.email "
            "https://www.googleapis.com/auth/gmail.readonly"
        ),
    }


def exchange_with_payload(settings, payload):
    def handler(request):
        return httpx.Response(200, json=payload)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(settings, client)

        return token_client.exchange_code(
            code=AUTHORIZATION_CODE,
            code_verifier=CODE_VERIFIER,
        )


def test_token_client_sends_correct_authorization_code_exchange_request(
    google_settings,
    token_payload,
):
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(200, json=token_payload)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        token_client.exchange_code(
            code=AUTHORIZATION_CODE,
            code_verifier=CODE_VERIFIER,
        )

    assert len(requests) == 1

    request = requests[0]

    assert request.method == "POST"
    assert str(request.url) == TOKEN_URL

    assert request.headers["content-type"].startswith("application/x-www-form-urlencoded")

    assert parse_qs(request.content.decode("utf-8")) == {
        "client_id": [CLIENT_ID],
        "client_secret": [CLIENT_SECRET],
        "code": [AUTHORIZATION_CODE.get_secret_value()],
        "code_verifier": [CODE_VERIFIER.get_secret_value()],
        "redirect_uri": [REDIRECT_URI],
        "grant_type": ["authorization_code"],
    }

    assert CLIENT_SECRET not in str(request.url)

    assert request.extensions["timeout"] == {
        "connect": 10.0,
        "read": 10.0,
        "write": 10.0,
        "pool": 10.0,
    }


def test_token_client_parses_successful_token_response(
    google_settings,
    token_payload,
):
    before = datetime.now(UTC)

    result = exchange_with_payload(
        google_settings,
        token_payload,
    )

    after = datetime.now(UTC)

    assert isinstance(result.access_token, SecretStr)
    assert isinstance(result.refresh_token, SecretStr)
    assert isinstance(result.id_token, SecretStr)

    assert result.access_token.get_secret_value() == "sample-access-token"
    assert result.refresh_token.get_secret_value() == "sample-refresh-token"
    assert result.id_token.get_secret_value() == "sample-id-token"

    assert result.token_type == "Bearer"

    assert before + timedelta(seconds=3600) <= result.expires_at <= after + timedelta(seconds=3600)

    assert (
        before + timedelta(seconds=86400)
        <= result.refresh_token_expires_at
        <= after + timedelta(seconds=86400)
    )

    assert result.granted_scopes == (
        "openid",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/gmail.readonly",
    )


def test_token_client_accepts_response_without_refresh_token(
    google_settings,
    token_payload,
):
    token_payload.pop("refresh_token")
    token_payload.pop("refresh_token_expires_in")

    result = exchange_with_payload(
        google_settings,
        token_payload,
    )

    assert result.access_token.get_secret_value() == "sample-access-token"
    assert result.refresh_token is None
    assert result.refresh_token_expires_at is None


def test_token_client_accepts_refresh_token_without_expiry(
    google_settings,
    token_payload,
):
    token_payload.pop("refresh_token_expires_in")

    result = exchange_with_payload(
        google_settings,
        token_payload,
    )

    assert result.refresh_token.get_secret_value() == "sample-refresh-token"
    assert result.refresh_token_expires_at is None


def test_token_client_deduplicates_granted_scopes(
    google_settings,
    token_payload,
):
    token_payload["scope"] = "openid email openid profile email"

    result = exchange_with_payload(
        google_settings,
        token_payload,
    )

    assert result.granted_scopes == (
        "openid",
        "email",
        "profile",
    )


def test_token_response_representation_does_not_expose_secrets(
    google_settings,
    token_payload,
):
    result = exchange_with_payload(
        google_settings,
        token_payload,
    )

    representation = repr(result)

    assert "sample-access-token" not in representation
    assert "sample-refresh-token" not in representation
    assert "sample-id-token" not in representation


def test_token_client_rejects_unconfigured_google_oauth():
    settings = Settings(_env_file=None)

    def handler(request):
        pytest.fail("Unexpected Google token request")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(settings, client)

        with pytest.raises(GoogleTokenExchangeError):
            token_client.exchange_code(
                code=AUTHORIZATION_CODE,
                code_verifier=CODE_VERIFIER,
            )


@pytest.mark.parametrize(
    "code",
    ["", "   "],
)
def test_token_client_rejects_empty_authorization_code(
    google_settings,
    code,
):
    def handler(request):
        pytest.fail("Unexpected Google token request")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        with pytest.raises(GoogleTokenExchangeError):
            token_client.exchange_code(
                code=SecretStr(code),
                code_verifier=CODE_VERIFIER,
            )


@pytest.mark.parametrize(
    "invalid_verifier",
    [
        "",
        "v" * 42,
        "v" * 129,
        "v" * 42 + "!",
    ],
)
def test_token_client_rejects_invalid_pkce_verifier(
    google_settings,
    invalid_verifier,
):
    def handler(request):
        pytest.fail("Unexpected Google token request")

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        with pytest.raises(GoogleTokenExchangeError):
            token_client.exchange_code(
                code=AUTHORIZATION_CODE,
                code_verifier=SecretStr(invalid_verifier),
            )


@pytest.mark.parametrize(
    "field",
    [
        "access_token",
        "refresh_token",
        "id_token",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        42,
        "   ",
    ],
)
def test_token_client_rejects_invalid_token_values(
    google_settings,
    token_payload,
    field,
    invalid_value,
):
    token_payload[field] = invalid_value

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token response",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


@pytest.mark.parametrize(
    "missing_field",
    [
        "access_token",
        "id_token",
    ],
)
def test_token_client_rejects_missing_required_tokens(
    google_settings,
    token_payload,
    missing_field,
):
    token_payload.pop(missing_field)

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token response",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


@pytest.mark.parametrize(
    "field",
    [
        "expires_in",
        "refresh_token_expires_in",
    ],
)
@pytest.mark.parametrize(
    "invalid_expiry",
    [
        True,
        0,
        -1,
        "3600",
        1.5,
        None,
    ],
)
def test_token_client_rejects_invalid_token_expiry(
    google_settings,
    token_payload,
    field,
    invalid_expiry,
):
    token_payload[field] = invalid_expiry

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token expiry",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


@pytest.mark.parametrize(
    "field",
    [
        "expires_in",
        "refresh_token_expires_in",
    ],
)
def test_token_client_rejects_token_expiry_overflow(
    google_settings,
    token_payload,
    field,
):
    token_payload[field] = 10**100

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token expiry",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


@pytest.mark.parametrize(
    "invalid_token_type",
    [
        None,
        "MAC",
    ],
)
def test_token_client_rejects_unsupported_token_type(
    google_settings,
    token_payload,
    invalid_token_type,
):
    token_payload["token_type"] = invalid_token_type

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Unsupported Google token type",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


def test_token_client_normalizes_bearer_token_type(
    google_settings,
    token_payload,
):
    token_payload["token_type"] = "bearer"

    result = exchange_with_payload(
        google_settings,
        token_payload,
    )

    assert result.token_type == "Bearer"


@pytest.mark.parametrize(
    "invalid_scope",
    [
        None,
        ["openid"],
        "   ",
    ],
)
def test_token_client_rejects_invalid_granted_scopes(
    google_settings,
    token_payload,
    invalid_scope,
):
    token_payload["scope"] = invalid_scope

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token scopes",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


def test_token_client_rejects_missing_granted_scopes(
    google_settings,
    token_payload,
):
    token_payload.pop("scope")

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token scopes",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


@pytest.mark.parametrize(
    "invalid_payload",
    [
        [],
        42,
        "not-an-object",
    ],
)
def test_token_client_rejects_non_object_token_response(
    google_settings,
    invalid_payload,
):
    with pytest.raises(
        GoogleTokenExchangeError,
        match="Invalid Google token response",
    ):
        exchange_with_payload(
            google_settings,
            invalid_payload,
        )


def test_token_client_rejects_refresh_expiry_without_refresh_token(
    google_settings,
    token_payload,
):
    token_payload.pop("refresh_token")

    with pytest.raises(
        GoogleTokenExchangeError,
        match="Refresh token expiry requires a refresh token",
    ):
        exchange_with_payload(
            google_settings,
            token_payload,
        )


@pytest.mark.parametrize(
    "status_code",
    [
        400,
        429,
        500,
        201,
    ],
)
def test_token_client_rejects_unexpected_http_status(
    google_settings,
    status_code,
):
    def handler(request):
        return httpx.Response(
            status_code,
            json={
                "error": "sample-provider-error",
                "error_description": CLIENT_SECRET,
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        with pytest.raises(GoogleTokenExchangeError) as error:
            token_client.exchange_code(
                code=AUTHORIZATION_CODE,
                code_verifier=CODE_VERIFIER,
            )

    assert str(error.value) == "Google token exchange failed"
    assert CLIENT_SECRET not in str(error.value)
    assert "sample-provider-error" not in str(error.value)


@pytest.mark.parametrize(
    "status_code",
    [
        307,
        308,
    ],
)
def test_token_client_does_not_follow_token_endpoint_redirects(
    google_settings,
    status_code,
):
    requests = []

    def handler(request):
        requests.append(request)

        assert str(request.url) == TOKEN_URL

        return httpx.Response(
            status_code,
            headers={
                "Location": "https://untrusted.example/token",
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        with pytest.raises(
            GoogleTokenExchangeError,
            match="Google token exchange failed",
        ):
            token_client.exchange_code(
                code=AUTHORIZATION_CODE,
                code_verifier=CODE_VERIFIER,
            )

    assert len(requests) == 1


@pytest.mark.parametrize(
    "exception_type",
    [
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.RemoteProtocolError,
    ],
)
def test_token_client_handles_network_failures(
    google_settings,
    exception_type,
):
    requests = []

    def handler(request):
        requests.append(request)

        raise exception_type(
            f"Simulated network failure: {CLIENT_SECRET}",
            request=request,
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        with pytest.raises(GoogleTokenExchangeError) as error:
            token_client.exchange_code(
                code=AUTHORIZATION_CODE,
                code_verifier=CODE_VERIFIER,
            )

    assert str(error.value) == "Google token endpoint request failed"
    assert CLIENT_SECRET not in str(error.value)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "invalid_content",
    [
        b"not-valid-json",
        b"\xff",
    ],
)
def test_token_client_rejects_malformed_json_response(
    google_settings,
    invalid_content,
):
    def handler(request):
        return httpx.Response(
            200,
            content=invalid_content,
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        with pytest.raises(
            GoogleTokenExchangeError,
            match="Invalid Google token response",
        ):
            token_client.exchange_code(
                code=AUTHORIZATION_CODE,
                code_verifier=CODE_VERIFIER,
            )


def test_token_client_calculates_expiry_from_request_start(
    google_settings,
    token_payload,
    monkeypatch,
):
    request_started_at = datetime(
        2026,
        12,
        20,
        tzinfo=UTC,
    )

    current_time = request_started_at

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return current_time

    monkeypatch.setattr(
        "app.auth.google_token_client.datetime",
        FrozenDatetime,
    )

    def handler(request):
        nonlocal current_time

        current_time += timedelta(seconds=30)

        return httpx.Response(
            200,
            json=token_payload,
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        token_client = GoogleTokenClient(
            google_settings,
            client,
        )

        result = token_client.exchange_code(
            code=AUTHORIZATION_CODE,
            code_verifier=CODE_VERIFIER,
        )

    assert result.expires_at == (request_started_at + timedelta(seconds=3600))

    assert result.refresh_token_expires_at == (request_started_at + timedelta(seconds=86400))
