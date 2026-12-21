import re
from collections.abc import Sequence

from app.auth.google_oauth import (
    PURPOSE_SCOPES,
    GoogleOAuthError,
    GoogleOAuthPurpose,
)

SCOPE_TOKEN_PATTERN = re.compile(r"[\x21\x23-\x5b\x5d-\x7e]+")

GOOGLE_SCOPE_ALIASES = {
    "https://www.googleapis.com/auth/userinfo.email": "email",
    "https://www.googleapis.com/auth/userinfo.profile": "profile",
}

OPTIONAL_IDENTITY_SCOPES = frozenset({"profile"})


class GoogleScopeError(GoogleOAuthError):
    pass


def normalize_google_scopes(
    granted_scopes: Sequence[str],
) -> tuple[str, ...]:
    if not isinstance(granted_scopes, Sequence) or isinstance(
        granted_scopes, (str, bytes, bytearray)
    ):
        raise GoogleScopeError("Invalid Google scope collection")

    normalized = []

    for scope in granted_scopes:
        if not isinstance(scope, str) or SCOPE_TOKEN_PATTERN.fullmatch(scope) is None:
            raise GoogleScopeError("Invalid Google scope value")

        normalized.append(GOOGLE_SCOPE_ALIASES.get(scope, scope))

    return tuple(dict.fromkeys(normalized))


def validate_google_scopes(
    *,
    purpose: GoogleOAuthPurpose | str,
    granted_scopes: Sequence[str],
) -> tuple[str, ...]:
    try:
        resolved_purpose = GoogleOAuthPurpose(purpose)
    except ValueError:
        raise GoogleScopeError("Unsupported Google OAuth purpose") from None

    normalized_scopes = normalize_google_scopes(
        granted_scopes,
    )

    required_scopes = (
        set(normalize_google_scopes(PURPOSE_SCOPES[resolved_purpose])) - OPTIONAL_IDENTITY_SCOPES
    )

    if not required_scopes.issubset(normalized_scopes):
        raise GoogleScopeError("Required Google permissions were not granted")

    return normalized_scopes
