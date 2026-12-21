from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from urllib.parse import parse_qs

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.auth.google_token_client import (
    GOOGLE_TOKEN_URL,
    GoogleRefreshTokenRejectedError,
    GoogleRefreshTokenResponse,
    GoogleTokenClient,
    GoogleTokenRefreshError,
)
from app.core.config import Settings

GMAIL_READ_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"

REFRESH_TOKEN = SecretStr("stored-refresh-token")


@pytest.fixture
def refresh_settings():
    return Settings(
        _env_file=None,
        environment="test",
        google_client_id="test-google-client-id",
        google_client_secret=SecretStr("test-google-client-secret"),
        google_redirect_uri=("http://127.0.0.1:8000/auth/google/callback"),
        token_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
    )


def valid_refresh_payload():
    return {
        "access_token": "refreshed-access-token",
        "expires_in": 3600,
        "token_type": "bEaReR",
        "scope": (
            "openid "
            "https://www.googleapis.com/auth/userinfo.email "
            "https://www.googleapis.com/auth/userinfo.profile "
            f"{GMAIL_READ_SCOPE} "
            f"{GMAIL_READ_SCOPE}"
        ),
    }


def refresh_with_response(settings, response):
    transport = httpx.MockTransport(lambda request: response)

    with httpx.Client(transport=transport) as client:
        return GoogleTokenClient(
            settings,
            client,
        ).refresh_access_token(
            refresh_token=REFRESH_TOKEN,
        )


def test_refresh_sends_expected_google_token_request(
    refresh_settings,
):
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(
            200,
            json=valid_refresh_payload(),
        )

    transport = httpx.MockTransport(handler)

    before = datetime.now(UTC)

    with httpx.Client(transport=transport) as client:
        result = GoogleTokenClient(
            refresh_settings,
            client,
        ).refresh_access_token(
            refresh_token=REFRESH_TOKEN,
        )

    after = datetime.now(UTC)

    assert len(requests) == 1

    request = requests[0]

    assert request.method == "POST"
    assert str(request.url) == GOOGLE_TOKEN_URL

    assert request.headers["accept"] == ("application/json")

    assert request.headers["content-type"].startswith("application/x-www-form-urlencoded")

    assert parse_qs(request.content.decode("utf-8")) == {
        "client_id": ["test-google-client-id"],
        "client_secret": ["test-google-client-secret"],
        "grant_type": ["refresh_token"],
        "refresh_token": ["stored-refresh-token"],
    }

    assert isinstance(
        result,
        GoogleRefreshTokenResponse,
    )

    assert result.access_token == SecretStr("refreshed-access-token")

    assert result.token_type == "Bearer"

    assert result.refresh_token is None
    assert result.refresh_token_expires_at is None

    assert result.granted_scopes == (
        "openid",
        "email",
        "profile",
        GMAIL_READ_SCOPE,
    )

    assert before + timedelta(hours=1) <= result.expires_at <= after + timedelta(hours=1)

    assert "refreshed-access-token" not in repr(result)


def test_refresh_accepts_rotated_refresh_token(
    refresh_settings,
):
    payload = valid_refresh_payload()

    payload.update(
        {
            "refresh_token": "rotated-refresh-token",
            "refresh_token_expires_in": 604800,
            "id_token": "optional-google-id-token",
        }
    )

    before = datetime.now(UTC)

    result = refresh_with_response(
        refresh_settings,
        httpx.Response(200, json=payload),
    )

    after = datetime.now(UTC)

    assert result.refresh_token == SecretStr("rotated-refresh-token")

    assert (
        before + timedelta(days=7) <= result.refresh_token_expires_at <= after + timedelta(days=7)
    )

    assert "rotated-refresh-token" not in repr(result)
    assert "optional-google-id-token" not in repr(result)


def test_refresh_rejects_unconfigured_google_oauth():
    settings = Settings(
        _env_file=None,
        google_client_id=None,
        google_client_secret=None,
        google_redirect_uri=None,
    )

    handler = Mock(side_effect=AssertionError("Unexpected network request"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GoogleTokenRefreshError):
            GoogleTokenClient(
                settings,
                client,
            ).refresh_access_token(
                refresh_token=REFRESH_TOKEN,
            )

    handler.assert_not_called()


@pytest.mark.parametrize(
    "token",
    ["", "   "],
)
def test_refresh_rejects_blank_refresh_token(
    refresh_settings,
    token,
):
    handler = Mock(side_effect=AssertionError("Unexpected network request"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GoogleTokenRefreshError):
            GoogleTokenClient(
                refresh_settings,
                client,
            ).refresh_access_token(
                refresh_token=SecretStr(token),
            )

    handler.assert_not_called()


def test_refresh_distinguishes_rejected_refresh_token(
    refresh_settings,
):
    response = httpx.Response(
        400,
        json={
            "error": "invalid_grant",
            "error_description": "sensitive-provider-detail",
        },
    )

    with pytest.raises(GoogleRefreshTokenRejectedError) as error:
        refresh_with_response(
            refresh_settings,
            response,
        )

    assert isinstance(
        error.value,
        GoogleTokenRefreshError,
    )

    assert "sensitive-provider-detail" not in str(error.value)

    assert REFRESH_TOKEN.get_secret_value() not in str(error.value)


@pytest.mark.parametrize(
    "status_code",
    [302, 400, 401, 403, 429, 500],
)
def test_refresh_rejects_unsuccessful_http_responses(
    refresh_settings,
    status_code,
):
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(
            status_code,
            headers={
                "Location": "https://untrusted.example/token",
            },
            json={
                "error": "invalid_request",
                "error_description": "sensitive-provider-detail",
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as client:
        with pytest.raises(GoogleTokenRefreshError) as error:
            GoogleTokenClient(
                refresh_settings,
                client,
            ).refresh_access_token(
                refresh_token=REFRESH_TOKEN,
            )

    assert len(requests) == 1

    assert not isinstance(
        error.value,
        GoogleRefreshTokenRejectedError,
    )

    assert "sensitive-provider-detail" not in str(error.value)


def test_refresh_handles_non_json_error_response(
    refresh_settings,
):
    with pytest.raises(GoogleTokenRefreshError) as error:
        refresh_with_response(
            refresh_settings,
            httpx.Response(
                400,
                text="sensitive-error-content",
            ),
        )

    assert "sensitive-error-content" not in str(error.value)


@pytest.mark.parametrize(
    "error_type",
    [
        httpx.ConnectError,
        httpx.ReadTimeout,
    ],
)
def test_refresh_handles_transport_failure(
    refresh_settings,
    error_type,
):
    def handler(request):
        raise error_type(
            "sensitive-network-detail",
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GoogleTokenRefreshError) as error:
            GoogleTokenClient(
                refresh_settings,
                client,
            ).refresh_access_token(
                refresh_token=REFRESH_TOKEN,
            )

    assert "sensitive-network-detail" not in str(error.value)


def test_refresh_rejects_malformed_success_response(
    refresh_settings,
):
    with pytest.raises(GoogleTokenRefreshError):
        refresh_with_response(
            refresh_settings,
            httpx.Response(
                200,
                text="invalid-json",
            ),
        )


@pytest.mark.parametrize(
    "payload",
    [[], "invalid-response"],
)
def test_refresh_rejects_non_object_response(
    refresh_settings,
    payload,
):
    with pytest.raises(GoogleTokenRefreshError):
        refresh_with_response(
            refresh_settings,
            httpx.Response(
                200,
                json=payload,
            ),
        )


@pytest.mark.parametrize(
    "field",
    [
        "access_token",
        "expires_in",
        "token_type",
        "scope",
    ],
)
def test_refresh_rejects_missing_required_response_fields(
    refresh_settings,
    field,
):
    payload = valid_refresh_payload()

    payload.pop(field)

    with pytest.raises(GoogleTokenRefreshError):
        refresh_with_response(
            refresh_settings,
            httpx.Response(
                200,
                json=payload,
            ),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"access_token": ""},
        {"access_token": 123},
        {"expires_in": True},
        {"expires_in": 0},
        {"expires_in": 10**30},
        {"token_type": "Basic"},
        {"scope": "   "},
        {"scope": 42},
        {"scope": 'bad"scope'},
        {"refresh_token": None},
        {"refresh_token_expires_in": -1},
        {
            "refresh_token": "rotated-token",
            "refresh_token_expires_in": -1,
        },
    ],
)
def test_refresh_rejects_invalid_response_fields(
    refresh_settings,
    overrides,
):
    payload = valid_refresh_payload()

    payload.update(overrides)

    with pytest.raises(GoogleTokenRefreshError):
        refresh_with_response(
            refresh_settings,
            httpx.Response(
                200,
                json=payload,
            ),
        )


def test_refresh_accepts_updated_expiry_without_rotated_token():
    settings = Settings(
        _env_file=None,
        environment="test",
        google_client_id="test-google-client-id",
        google_client_secret=SecretStr("test-google-client-secret"),
        google_redirect_uri=("http://127.0.0.1:8000/auth/google/callback"),
        token_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
    )

    def handler(request):
        return httpx.Response(
            200,
            json={
                "access_token": "new-test-access-token",
                "expires_in": 3600,
                "refresh_token_expires_in": 259200,
                "scope": ("openid email profile https://www.googleapis.com/auth/gmail.readonly"),
                "token_type": "Bearer",
                "id_token": "synthetic-id-token",
            },
        )

    before = datetime.now(UTC)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        trust_env=False,
    ) as client:
        result = GoogleTokenClient(
            settings,
            client,
        ).refresh_access_token(
            refresh_token=SecretStr("existing-test-refresh-token"),
        )

    after = datetime.now(UTC)

    assert result.access_token == SecretStr("new-test-access-token")

    assert result.refresh_token is None

    assert (
        before + timedelta(days=3) <= result.refresh_token_expires_at <= after + timedelta(days=3)
    )
