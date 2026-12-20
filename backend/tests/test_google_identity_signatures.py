import base64
import hashlib
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import httpx
import pytest
from cryptography import x509
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from google.auth import crypt, jwt
from google.auth.transport import Request, Response
from pydantic import SecretStr

from app.auth.google_certificate_transport import GoogleCertificateRequest
from app.auth.google_identity import (
    GoogleIdentityVerificationError,
    GoogleIdentityVerifier,
)
from app.core.config import Settings

CLIENT_ID = "test-google-client-id"
KEY_ID = "test-signing-key"
CERTIFICATE_URL = "https://www.googleapis.com/oauth2/v1/certs"

NONCE = "test-identity-verification-nonce"

NONCE_DIGEST = hashlib.sha256(NONCE.encode("utf-8")).hexdigest()


@pytest.fixture
def google_settings():
    return Settings(
        _env_file=None,
        environment="test",
        google_client_id=CLIENT_ID,
        google_client_secret=SecretStr("test-client-secret"),
        google_redirect_uri="http://127.0.0.1:8000/auth/google/callback",
        token_encryption_key=SecretStr(Fernet.generate_key().decode("ascii")),
    )


@pytest.fixture(scope="module")
def trusted_private_key():
    return rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )


@pytest.fixture(scope="module")
def untrusted_private_key():
    return rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )


@pytest.fixture(scope="module")
def trusted_certificate(trusted_private_key):
    now = datetime.now(UTC)

    name = x509.Name(
        [
            x509.NameAttribute(
                NameOID.COMMON_NAME,
                "CareerPilotAI Test Signing Certificate",
            ),
        ]
    )

    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(trusted_private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(
            trusted_private_key,
            hashes.SHA256(),
        )
    )

    return certificate.public_bytes(
        serialization.Encoding.PEM,
    ).decode("ascii")


@pytest.fixture
def certificate_request(trusted_certificate):
    response = Mock(spec=Response)
    response.status = 200
    response.headers = {}
    response.data = json.dumps(
        {
            KEY_ID: trusted_certificate,
        }
    ).encode("utf-8")

    request = Mock(spec=Request)
    request.return_value = response

    return request


@pytest.fixture
def verifier(google_settings, certificate_request):
    return GoogleIdentityVerifier(
        google_settings,
        certificate_request,
    )


@pytest.fixture
def signed_claims():
    now = int(datetime.now(UTC).timestamp())

    return {
        "iss": "https://accounts.google.com",
        "aud": CLIENT_ID,
        "sub": "google-signed-test-user",
        "email": "candidate@example.com",
        "email_verified": True,
        "name": "Verified Candidate",
        "nonce": NONCE,
        "iat": now - 10,
        "exp": now + 3600,
    }


def create_signed_token(
    private_key,
    claims,
    key_id=KEY_ID,
):
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    signer = crypt.RSASigner.from_string(
        private_pem,
        key_id=key_id,
    )

    encoded_token = jwt.encode(
        signer,
        claims,
    )

    return SecretStr(encoded_token.decode("ascii"))


def encode_json_segment(value):
    return base64.urlsafe_b64encode(json.dumps(value).encode("utf-8")).decode("ascii").rstrip("=")


def test_verifier_accepts_correctly_signed_google_identity_token(
    verifier,
    trusted_private_key,
    signed_claims,
    certificate_request,
):
    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    identity = verifier.verify(
        id_token=token,
        expected_nonce_digest=NONCE_DIGEST,
    )

    assert identity.subject == "google-signed-test-user"
    assert identity.email == "candidate@example.com"
    assert identity.display_name == "Verified Candidate"

    certificate_request.assert_called_once_with(
        CERTIFICATE_URL,
        method="GET",
    )


def test_verifier_rejects_token_signed_with_untrusted_private_key(
    verifier,
    untrusted_private_key,
    signed_claims,
):
    token = create_signed_token(
        untrusted_private_key,
        signed_claims,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_rejects_unknown_signing_key_id(
    verifier,
    trusted_private_key,
    signed_claims,
):
    token = create_signed_token(
        trusted_private_key,
        signed_claims,
        key_id="unknown-key-id",
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_rejects_tampered_signed_token(
    verifier,
    trusted_private_key,
    signed_claims,
):
    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    header, _, signature = token.get_secret_value().split(".")

    signed_claims["sub"] = "forged-google-user"

    modified_payload = encode_json_segment(
        signed_claims,
    )

    tampered_token = SecretStr(f"{header}.{modified_payload}.{signature}")

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=tampered_token,
            expected_nonce_digest=NONCE_DIGEST,
        )


@pytest.mark.parametrize(
    "invalid_timing",
    [
        "expired",
        "future-issued",
    ],
)
def test_verifier_rejects_invalid_signed_token_timestamps(
    verifier,
    trusted_private_key,
    signed_claims,
    invalid_timing,
):
    now = int(datetime.now(UTC).timestamp())

    if invalid_timing == "expired":
        signed_claims["iat"] = now - 3600
        signed_claims["exp"] = now - 60
    else:
        signed_claims["iat"] = now + 600
        signed_claims["exp"] = now + 3600

    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("iss", "https://untrusted.example"),
        ("aud", "different-client-id"),
        ("nonce", "different-nonce"),
        ("email_verified", False),
        ("azp", "different-client-id"),
    ],
)
def test_verifier_rejects_signed_tokens_with_invalid_claims(
    verifier,
    trusted_private_key,
    signed_claims,
    field,
    invalid_value,
):
    signed_claims[field] = invalid_value

    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


@pytest.mark.parametrize(
    "missing_claim",
    [
        "iss",
        "aud",
        "iat",
        "exp",
        "nonce",
        "sub",
        "email",
    ],
)
def test_verifier_rejects_signed_tokens_with_missing_claims(
    verifier,
    trusted_private_key,
    signed_claims,
    missing_claim,
):
    signed_claims.pop(missing_claim)

    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_rejects_unsigned_token(
    verifier,
    signed_claims,
):
    header = encode_json_segment(
        {
            "alg": "none",
            "typ": "JWT",
        }
    )

    payload = encode_json_segment(signed_claims)

    token = SecretStr(f"{header}.{payload}.")

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_rejects_malformed_token(verifier):
    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=SecretStr("not-a-valid-jwt"),
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_handles_certificate_endpoint_failure(
    verifier,
    trusted_private_key,
    signed_claims,
    certificate_request,
):
    certificate_request.return_value.status = 503

    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_verifier_rejects_malformed_certificate_response(
    verifier,
    trusted_private_key,
    signed_claims,
    certificate_request,
):
    certificate_request.return_value.data = b"invalid-json"

    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    with pytest.raises(GoogleIdentityVerificationError):
        verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )


def test_google_identity_verification_with_httpx_certificate_transport(
    google_settings,
    trusted_certificate,
    trusted_private_key,
    signed_claims,
):
    requests = []

    def handler(request):
        requests.append(request)

        assert str(request.url) == CERTIFICATE_URL
        assert request.method == "GET"

        return httpx.Response(
            200,
            json={
                KEY_ID: trusted_certificate,
            },
        )

    token = create_signed_token(
        trusted_private_key,
        signed_claims,
    )

    with httpx.Client(
        transport=httpx.MockTransport(handler),
    ) as client:
        certificate_request = GoogleCertificateRequest(client)

        verifier = GoogleIdentityVerifier(
            google_settings,
            certificate_request,
        )

        identity = verifier.verify(
            id_token=token,
            expected_nonce_digest=NONCE_DIGEST,
        )

    assert identity.subject == "google-signed-test-user"
    assert identity.email == "candidate@example.com"
    assert identity.display_name == "Verified Candidate"

    assert len(requests) == 1
