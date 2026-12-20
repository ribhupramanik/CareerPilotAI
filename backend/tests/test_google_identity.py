import hashlib
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from cryptography.fernet import Fernet
from google.auth.exceptions import TransportError
from google.auth.transport import Request
from pydantic import SecretStr

from app.auth.google_identity import (
    GoogleIdentityVerificationError,
    GoogleIdentityVerifier,
)
from app.core.config import Settings

CLIENT_ID = "test-google-client-id"
CLIENT_SECRET = "test-google-client-secret"
REDIRECT_URI = "http://127.0.0.1:8000/auth/google/callback"
ID_TOKEN = SecretStr("sample-google-id-token")
NONCE = "sample-authorization-nonce"

NONCE_DIGEST = hashlib.sha256(NONCE.encode("utf-8")).hexdigest()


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
def google_request():
    return Mock(spec=Request)


@pytest.fixture
def verifier(google_settings, google_request):
    return GoogleIdentityVerifier(
        google_settings,
        google_request,
    )


@pytest.fixture
def verified_claims():
    now = int(datetime.now(UTC).timestamp())

    return {
        "iss": "https://accounts.google.com",
        "aud": CLIENT_ID,
        "sub": "google-user-123456789",
        "email": "candidate@example.com",
        "email_verified": True,
        "name": "Test Candidate",
        "nonce": NONCE,
        "iat": now,
        "exp": now + 3600,
    }


@pytest.fixture
def token_verification(monkeypatch, verified_claims):
    verification_mock = Mock(
        return_value=verified_claims,
    )

    monkeypatch.setattr(
        "app.auth.google_identity.verify_oauth2_token",
        verification_mock,
    )

    return verification_mock


@pytest.mark.parametrize(
    ("issuer", "authorized_party"),
    [
        ("https://accounts.google.com", None),
        ("accounts.google.com", CLIENT_ID),
    ],
)
def test_verifier_returns_verified_google_identity(
    verifier,
    verified_claims,
    token_verification,
    google_request,
    issuer,
    authorized_party,
):
    verified_claims["iss"] = issuer

    if authorized_party is not None:
        verified_claims["azp"] = authorized_party

    identity = verifier.verify(
        id_token=ID_TOKEN,
        expected_nonce_digest=NONCE_DIGEST,
    )

    assert identity.subject == "google-user-123456789"
    assert identity.email == "candidate@example.com"
    assert identity.display_name == "Test Candidate"

    token_verification.assert_called_once_with(
        ID_TOKEN.get_secret_value(),
        google_request,
        audience=CLIENT_ID,
        clock_skew_in_seconds=0,
    )


@pytest.mark.parametrize(
    ("name", "expected_name"),
    [
        (None, None),
        ("   ", None),
        (42, None),
        ("  Test Candidate  ", "Test Candidate"),
        ("x" * 130, "x" * 100),
    ],
)
def test_verifier_normalizes_optional_display_name(
    verifier,
    verified_claims,
    token_verification,
    name,
    expected_name,
):
    if name is None:
        verified_claims.pop("name")
    else:
        verified_claims["name"] = name

    identity = verifier.verify(
        id_token=ID_TOKEN,
        expected_nonce_digest=NONCE_DIGEST,
    )

    assert identity.display_name == expected_name


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("iss", "https://untrusted.example"),
        ("aud", "incorrect-client-id"),
        ("aud", [CLIENT_ID, "another-client-id"]),
        ("azp", "another-client-id"),
        ("nonce", None),
        ("nonce", ""),
        ("nonce", "incorrect-nonce"),
        ("sub", None),
        ("sub", 123),
        ("sub", "   "),
        ("sub", "x" * 256),
        ("email", None),
        ("email", 42),
        ("email", "invalid-email"),
        ("email", "a" * 250 + "@example.com"),
        ("email_verified", False),
        ("email_verified", "true"),
        ("email_verified", 1),
        ("email_verified", None),
    ],
)
def test_verifier_rejects_invalid_google_identity_claims(
    verifier,
    verified_claims,
    token_verification,
    field,
    invalid_value,
):
    verified_claims[field] = invalid_value

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=ID_TOKEN,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_rejects_unconfigured_google_oauth(
    google_request,
    token_verification,
):
    settings = Settings(_env_file=None)

    verifier = GoogleIdentityVerifier(
        settings,
        google_request,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=ID_TOKEN,
            expected_nonce_digest=NONCE_DIGEST,
        )

    token_verification.assert_not_called()


@pytest.mark.parametrize(
    "invalid_digest",
    [
        "",
        "x" * 64,
        "a" * 63,
    ],
)
def test_verifier_rejects_invalid_expected_nonce_digest(
    verifier,
    token_verification,
    invalid_digest,
):
    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=ID_TOKEN,
            expected_nonce_digest=invalid_digest,
        )

    token_verification.assert_not_called()


@pytest.mark.parametrize(
    "invalid_token",
    [
        "",
        "   ",
    ],
)
def test_verifier_rejects_empty_google_id_token(
    verifier,
    token_verification,
    invalid_token,
):
    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=SecretStr(invalid_token),
            expected_nonce_digest=NONCE_DIGEST,
        )

    token_verification.assert_not_called()


@pytest.mark.parametrize(
    "exception_type",
    [
        ValueError,
        TransportError,
    ],
)
def test_verifier_handles_google_verification_failures(
    verifier,
    token_verification,
    exception_type,
):
    token_verification.side_effect = exception_type(
        ID_TOKEN.get_secret_value(),
    )

    with pytest.raises(GoogleIdentityVerificationError) as error:
        verifier.verify(
            id_token=ID_TOKEN,
            expected_nonce_digest=NONCE_DIGEST,
        )

    assert ID_TOKEN.get_secret_value() not in str(error.value)


@pytest.mark.parametrize(
    "invalid_claims",
    [
        None,
        [],
    ],
)
def test_verifier_rejects_non_dictionary_identity_claims(
    verifier,
    token_verification,
    invalid_claims,
):
    token_verification.return_value = invalid_claims

    with pytest.raises(
        GoogleIdentityVerificationError,
        match="Invalid Google identity claims",
    ):
        verifier.verify(
            id_token=ID_TOKEN,
            expected_nonce_digest=NONCE_DIGEST,
        )
