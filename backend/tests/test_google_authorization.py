import base64
import hashlib
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.auth.google_oauth import (
    GoogleOAuthError,
    GoogleOAuthPurpose,
    create_google_authorization_request,
)
from app.core.config import Settings

CLIENT_ID = "synthetic.apps.googleusercontent.com"
CLIENT_SECRET = "synthetic-google-secret"

REDIRECT_URI = "http://127.0.0.1:8000/auth/google/callback"

IDENTITY_SCOPES = {"openid", "email", "profile"}


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        environment="development",
        google_client_id=CLIENT_ID,
        google_client_secret=SecretStr(CLIENT_SECRET),
        google_redirect_uri=REDIRECT_URI,
        token_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
    )


@pytest.mark.parametrize(
    ("purpose", "additional_scope"),
    [
        (
            GoogleOAuthPurpose.SIGN_IN,
            None,
        ),
        (
            GoogleOAuthPurpose.GMAIL_READ,
            "https://www.googleapis.com/auth/gmail.readonly",
        ),
        (
            GoogleOAuthPurpose.GMAIL_SEND,
            "https://www.googleapis.com/auth/gmail.send",
        ),
        (
            GoogleOAuthPurpose.CALENDAR_EVENTS,
            "https://www.googleapis.com/auth/calendar.events",
        ),
    ],
)
def test_authorization_request_uses_purpose_specific_scopes(
    settings,
    purpose,
    additional_scope,
):
    request = create_google_authorization_request(
        settings,
        purpose=purpose,
    )

    url = urlsplit(request.authorization_url)

    assert url.scheme == "https"
    assert url.netloc == "accounts.google.com"
    assert url.path == "/o/oauth2/v2/auth"

    parameters = parse_qs(url.query)

    assert parameters["client_id"] == [CLIENT_ID]
    assert parameters["redirect_uri"] == [REDIRECT_URI]
    assert parameters["response_type"] == ["code"]

    expected_scopes = IDENTITY_SCOPES.copy()

    if additional_scope is not None:
        expected_scopes.add(additional_scope)

    assert set(parameters["scope"][0].split()) == expected_scopes

    assert parameters["state"] == [request.state]
    assert parameters["nonce"] == [request.nonce]
    assert request.purpose == purpose

    if purpose == GoogleOAuthPurpose.SIGN_IN:
        assert parameters["access_type"] == ["online"]

        assert parameters["include_granted_scopes"] == ["false"]

        assert parameters["prompt"] == ["select_account"]

    else:
        assert parameters["access_type"] == ["offline"]

        assert parameters["include_granted_scopes"] == ["true"]

        assert set(parameters["prompt"][0].split()) == {"consent", "select_account"}

    assert "client_secret" not in parameters
    assert "code_verifier" not in parameters

    assert CLIENT_SECRET not in request.authorization_url


def test_authorization_request_uses_s256_pkce(settings):
    request = create_google_authorization_request(
        settings,
        purpose=GoogleOAuthPurpose.SIGN_IN,
    )

    assert isinstance(request.code_verifier, SecretStr)

    verifier = request.code_verifier.get_secret_value()

    assert re.fullmatch(
        r"[A-Za-z0-9._~-]{43,128}",
        verifier,
    )

    expected_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .decode("ascii")
        .rstrip("=")
    )

    parameters = parse_qs(urlsplit(request.authorization_url).query)

    assert parameters["code_challenge_method"] == ["S256"]

    assert parameters["code_challenge"] == [expected_challenge]

    assert verifier not in request.authorization_url


def test_authorization_requests_generate_unique_security_values(
    settings,
):
    first = create_google_authorization_request(
        settings,
        purpose=GoogleOAuthPurpose.SIGN_IN,
    )

    second = create_google_authorization_request(
        settings,
        purpose=GoogleOAuthPurpose.SIGN_IN,
    )

    assert len(first.state) >= 43
    assert len(first.nonce) >= 43

    assert first.state != first.nonce
    assert first.state != second.state
    assert first.nonce != second.nonce

    assert first.code_verifier.get_secret_value() != second.code_verifier.get_secret_value()


def test_authorization_request_expires_after_ten_minutes(
    settings,
):
    before = datetime.now(UTC)

    request = create_google_authorization_request(
        settings,
        purpose=GoogleOAuthPurpose.GMAIL_READ,
    )

    after = datetime.now(UTC)

    assert request.expires_at.utcoffset() is not None

    assert before + timedelta(minutes=10) <= request.expires_at <= after + timedelta(minutes=10)


def test_authorization_request_masks_sensitive_values(
    settings,
):
    request = create_google_authorization_request(
        settings,
        purpose=GoogleOAuthPurpose.SIGN_IN,
    )

    representation = repr(request)

    assert request.state not in representation
    assert request.nonce not in representation

    assert request.code_verifier.get_secret_value() not in representation

    assert request.authorization_url not in representation


def test_authorization_request_requires_google_configuration():
    settings = Settings(
        _env_file=None,
        google_client_id=None,
        google_client_secret=None,
        google_redirect_uri=None,
        token_encryption_key=None,
    )

    with pytest.raises(
        GoogleOAuthError,
        match="Google OAuth is not configured",
    ):
        create_google_authorization_request(
            settings,
            purpose=GoogleOAuthPurpose.SIGN_IN,
        )


def test_authorization_request_rejects_unsupported_purpose(
    settings,
):
    with pytest.raises(
        GoogleOAuthError,
        match="Unsupported Google OAuth purpose",
    ):
        create_google_authorization_request(
            settings,
            purpose="unsupported",
        )
