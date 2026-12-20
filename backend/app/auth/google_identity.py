import hashlib
import hmac
import re
from dataclasses import dataclass

from google.auth.exceptions import GoogleAuthError
from google.auth.transport import Request
from google.oauth2.id_token import verify_oauth2_token
from pydantic import SecretStr

from app.auth.google_oauth import GoogleOAuthError
from app.core.config import Settings

GOOGLE_ISSUERS = (
    "accounts.google.com",
    "https://accounts.google.com",
)

NONCE_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
NONCE_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
SUBJECT_PATTERN = re.compile(r"[\x21-\x7e]{1,255}")
EMAIL_PATTERN = re.compile(r"[^@\s\x00-\x1f\x7f]+@[^@\s\x00-\x1f\x7f]+")

MAX_EMAIL_LENGTH = 254
MAX_DISPLAY_NAME_LENGTH = 100


class GoogleIdentityVerificationError(GoogleOAuthError):
    pass


@dataclass(frozen=True, slots=True)
class GoogleIdentity:
    subject: str
    email: str
    display_name: str | None


class GoogleIdentityVerifier:
    def __init__(
        self,
        settings: Settings,
        request: Request,
    ) -> None:
        self._settings = settings
        self._request = request

    def verify(
        self,
        *,
        id_token: SecretStr,
        expected_nonce_digest: str,
    ) -> GoogleIdentity:
        client_id = self._settings.google_client_id

        if not client_id:
            raise GoogleIdentityVerificationError("Google OAuth is not configured")

        if NONCE_DIGEST_PATTERN.fullmatch(expected_nonce_digest) is None:
            raise GoogleIdentityVerificationError("Invalid expected nonce digest")

        raw_token = id_token.get_secret_value()

        if not raw_token.strip():
            raise GoogleIdentityVerificationError("Invalid Google ID token")

        try:
            claims = verify_oauth2_token(
                raw_token,
                self._request,
                audience=client_id,
                clock_skew_in_seconds=0,
            )
        except (GoogleAuthError, ValueError, TypeError, KeyError):
            raise GoogleIdentityVerificationError("Google ID token verification failed") from None

        if not isinstance(claims, dict):
            raise GoogleIdentityVerificationError("Invalid Google identity claims")

        if claims.get("iss") not in GOOGLE_ISSUERS:
            raise GoogleIdentityVerificationError("Invalid Google token issuer")

        if claims.get("aud") != client_id:
            raise GoogleIdentityVerificationError("Invalid Google token audience")

        if "azp" in claims and claims["azp"] != client_id:
            raise GoogleIdentityVerificationError("Invalid Google token authorized party")

        nonce = claims.get("nonce")

        if not isinstance(nonce, str) or NONCE_PATTERN.fullmatch(nonce) is None:
            raise GoogleIdentityVerificationError("Invalid Google token nonce")

        nonce_digest = hashlib.sha256(nonce.encode("utf-8")).hexdigest()

        if not hmac.compare_digest(
            nonce_digest,
            expected_nonce_digest,
        ):
            raise GoogleIdentityVerificationError("Google token nonce mismatch")

        subject = claims.get("sub")

        if not isinstance(subject, str) or SUBJECT_PATTERN.fullmatch(subject) is None:
            raise GoogleIdentityVerificationError("Invalid Google account identifier")

        email = claims.get("email")

        if (
            not isinstance(email, str)
            or len(email) > MAX_EMAIL_LENGTH
            or EMAIL_PATTERN.fullmatch(email) is None
        ):
            raise GoogleIdentityVerificationError("Invalid Google account email")

        if claims.get("email_verified") is not True:
            raise GoogleIdentityVerificationError("Google account email is not verified")

        name = claims.get("name")

        display_name = (
            name.replace("\x00", "").strip()[:MAX_DISPLAY_NAME_LENGTH] or None
            if isinstance(name, str)
            else None
        )

        return GoogleIdentity(
            subject=subject,
            email=email,
            display_name=display_name,
        )
