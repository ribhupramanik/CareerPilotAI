import base64
import hashlib
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from urllib.parse import urlencode

from pydantic import SecretStr

from app.core.config import Settings

GOOGLE_AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/v2/auth"

AUTHORIZATION_TTL = timedelta(minutes=10)

IDENTITY_SCOPES = (
    "openid",
    "email",
    "profile",
)


class GoogleOAuthError(ValueError):
    pass


class GoogleOAuthPurpose(StrEnum):
    SIGN_IN = "sign_in"
    GMAIL_READ = "gmail_read"
    GMAIL_SEND = "gmail_send"
    CALENDAR_EVENTS = "calendar_events"


PURPOSE_SCOPES = {
    GoogleOAuthPurpose.SIGN_IN: IDENTITY_SCOPES,
    GoogleOAuthPurpose.GMAIL_READ: (
        *IDENTITY_SCOPES,
        "https://www.googleapis.com/auth/gmail.readonly",
    ),
    GoogleOAuthPurpose.GMAIL_SEND: (
        *IDENTITY_SCOPES,
        "https://www.googleapis.com/auth/gmail.send",
    ),
    GoogleOAuthPurpose.CALENDAR_EVENTS: (
        *IDENTITY_SCOPES,
        "https://www.googleapis.com/auth/calendar.events",
    ),
}


@dataclass(frozen=True, slots=True)
class GoogleAuthorizationRequest:
    authorization_url: str = field(repr=False)
    state: str = field(repr=False)
    nonce: str = field(repr=False)
    code_verifier: SecretStr = field(repr=False)
    purpose: GoogleOAuthPurpose
    expires_at: datetime


def create_google_authorization_request(
    settings: Settings,
    *,
    purpose: GoogleOAuthPurpose | str,
) -> GoogleAuthorizationRequest:
    if not settings.google_oauth_enabled:
        raise GoogleOAuthError("Google OAuth is not configured")

    try:
        resolved_purpose = GoogleOAuthPurpose(purpose)
    except ValueError:
        raise GoogleOAuthError("Unsupported Google OAuth purpose") from None

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(48)

    code_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
        .decode("ascii")
        .rstrip("=")
    )

    is_sign_in = resolved_purpose == GoogleOAuthPurpose.SIGN_IN

    parameters = {
        "client_id": settings.google_client_id,
        "redirect_uri": settings.google_redirect_uri,
        "response_type": "code",
        "scope": " ".join(PURPOSE_SCOPES[resolved_purpose]),
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "online" if is_sign_in else "offline",
        "include_granted_scopes": ("false" if is_sign_in else "true"),
        "prompt": ("select_account" if is_sign_in else "consent select_account"),
    }

    authorization_url = f"{GOOGLE_AUTHORIZATION_URL}?{urlencode(parameters)}"

    return GoogleAuthorizationRequest(
        authorization_url=authorization_url,
        state=state,
        nonce=nonce,
        code_verifier=SecretStr(code_verifier),
        purpose=resolved_purpose,
        expires_at=datetime.now(UTC) + AUTHORIZATION_TTL,
    )
