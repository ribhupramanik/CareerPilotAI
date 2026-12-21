import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import SecretStr

from app.auth.google_oauth import GoogleOAuthError
from app.auth.google_scopes import GoogleScopeError, normalize_google_scopes
from app.core.config import Settings

GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
TOKEN_REQUEST_TIMEOUT = 10.0

PKCE_VERIFIER_PATTERN = re.compile(r"[A-Za-z0-9._~-]{43,128}")


class GoogleTokenExchangeError(GoogleOAuthError):
    pass


class GoogleTokenRefreshError(GoogleOAuthError):
    pass


class GoogleRefreshTokenRejectedError(GoogleTokenRefreshError):
    pass


@dataclass(frozen=True, slots=True)
class GoogleTokenResponse:
    access_token: SecretStr = field(repr=False)
    refresh_token: SecretStr | None = field(repr=False)
    id_token: SecretStr = field(repr=False)
    token_type: str
    expires_at: datetime
    refresh_token_expires_at: datetime | None
    granted_scopes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GoogleRefreshTokenResponse:
    access_token: SecretStr = field(repr=False)
    refresh_token: SecretStr | None = field(repr=False)
    token_type: str
    expires_at: datetime
    refresh_token_expires_at: datetime | None
    granted_scopes: tuple[str, ...]


def _required_secret(
    payload: dict[str, Any],
    name: str,
) -> SecretStr:
    value = payload.get(name)

    if not isinstance(value, str) or not value.strip():
        raise GoogleTokenExchangeError("Invalid Google token response")

    return SecretStr(value)


def _calculate_expiry(
    payload: dict[str, Any],
    name: str,
    requested_at: datetime,
) -> datetime:
    value = payload.get(name)

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GoogleTokenExchangeError("Invalid Google token expiry")

    try:
        return requested_at + timedelta(seconds=value)
    except OverflowError:
        raise GoogleTokenExchangeError("Invalid Google token expiry") from None


def _parse_token_response(
    payload: object,
    requested_at: datetime,
) -> GoogleTokenResponse:
    if not isinstance(payload, dict):
        raise GoogleTokenExchangeError("Invalid Google token response")

    access_token = _required_secret(payload, "access_token")
    id_token = _required_secret(payload, "id_token")

    token_type = payload.get("token_type")

    if not isinstance(token_type, str) or token_type.lower() != "bearer":
        raise GoogleTokenExchangeError("Unsupported Google token type")

    expires_at = _calculate_expiry(
        payload,
        "expires_in",
        requested_at,
    )

    scope = payload.get("scope")

    if not isinstance(scope, str) or not scope.strip():
        raise GoogleTokenExchangeError("Invalid Google token scopes")

    granted_scopes = tuple(dict.fromkeys(scope.split()))

    refresh_token = None
    refresh_token_expires_at = None

    if "refresh_token" in payload:
        refresh_token = _required_secret(
            payload,
            "refresh_token",
        )

    if "refresh_token_expires_in" in payload:
        if refresh_token is None:
            raise GoogleTokenExchangeError("Refresh token expiry requires a refresh token")

        refresh_token_expires_at = _calculate_expiry(
            payload,
            "refresh_token_expires_in",
            requested_at,
        )

    return GoogleTokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        id_token=id_token,
        token_type="Bearer",
        expires_at=expires_at,
        refresh_token_expires_at=refresh_token_expires_at,
        granted_scopes=granted_scopes,
    )


def _parse_refresh_token_response(
    payload: object,
    requested_at: datetime,
) -> GoogleRefreshTokenResponse:
    if not isinstance(payload, dict):
        raise GoogleTokenRefreshError("Invalid Google token refresh response")

    try:
        access_token = _required_secret(payload, "access_token")

        token_type = payload.get("token_type")

        if not isinstance(token_type, str) or token_type.lower() != "bearer":
            raise GoogleTokenRefreshError("Unsupported Google token type")

        expires_at = _calculate_expiry(
            payload,
            "expires_in",
            requested_at,
        )

        scope = payload.get("scope")

        if not isinstance(scope, str) or not scope.strip():
            raise GoogleTokenRefreshError("Invalid Google token scopes")

        granted_scopes = normalize_google_scopes(tuple(scope.split()))

        refresh_token = None
        refresh_token_expires_at = None

        if "refresh_token" in payload:
            refresh_token = _required_secret(
                payload,
                "refresh_token",
            )

        if "refresh_token_expires_in" in payload:
            if refresh_token is None:
                raise GoogleTokenRefreshError("Refresh token expiry requires a refresh token")

            refresh_token_expires_at = _calculate_expiry(
                payload,
                "refresh_token_expires_in",
                requested_at,
            )

    except (GoogleTokenExchangeError, GoogleScopeError):
        raise GoogleTokenRefreshError("Invalid Google token refresh response") from None

    return GoogleRefreshTokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="Bearer",
        expires_at=expires_at,
        refresh_token_expires_at=refresh_token_expires_at,
        granted_scopes=granted_scopes,
    )


def _is_rejected_refresh_token(
    response: httpx.Response,
) -> bool:
    if response.status_code != 400:
        return False

    try:
        payload = response.json()
    except ValueError:
        return False

    return isinstance(payload, dict) and payload.get("error") == "invalid_grant"


class GoogleTokenClient:
    def __init__(
        self,
        settings: Settings,
        client: httpx.Client,
    ) -> None:
        self._settings = settings
        self._client = client

    def refresh_access_token(
        self,
        *,
        refresh_token: SecretStr,
    ) -> GoogleRefreshTokenResponse:
        client_id = self._settings.google_client_id
        client_secret = self._settings.google_client_secret

        if not all((client_id, client_secret)):
            raise GoogleTokenRefreshError("Google OAuth is not configured")

        token = refresh_token.get_secret_value()

        if not token.strip():
            raise GoogleTokenRefreshError("Invalid Google refresh token")

        requested_at = datetime.now(UTC)

        try:
            response = self._client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret.get_secret_value(),
                    "refresh_token": token,
                    "grant_type": "refresh_token",
                },
                headers={
                    "Accept": "application/json",
                },
                timeout=TOKEN_REQUEST_TIMEOUT,
                follow_redirects=False,
            )

        except httpx.RequestError:
            raise GoogleTokenRefreshError("Google token endpoint request failed") from None

        if response.status_code != 200:
            if _is_rejected_refresh_token(response):
                raise GoogleRefreshTokenRejectedError("Google refresh token was rejected")

            raise GoogleTokenRefreshError("Google token refresh failed")

        try:
            payload = response.json()
        except ValueError:
            raise GoogleTokenRefreshError("Invalid Google token refresh response") from None

        return _parse_refresh_token_response(
            payload,
            requested_at,
        )

    def exchange_code(
        self,
        *,
        code: SecretStr,
        code_verifier: SecretStr,
    ) -> GoogleTokenResponse:
        client_id = self._settings.google_client_id
        client_secret = self._settings.google_client_secret
        redirect_uri = self._settings.google_redirect_uri

        if not all((client_id, client_secret, redirect_uri)):
            raise GoogleTokenExchangeError("Google OAuth is not configured")

        authorization_code = code.get_secret_value()
        verifier = code_verifier.get_secret_value()

        if not authorization_code.strip():
            raise GoogleTokenExchangeError("Invalid authorization code")

        if PKCE_VERIFIER_PATTERN.fullmatch(verifier) is None:
            raise GoogleTokenExchangeError("Invalid PKCE code verifier")

        requested_at = datetime.now(UTC)

        try:
            response = self._client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret.get_secret_value(),
                    "code": authorization_code,
                    "code_verifier": verifier,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
                headers={
                    "Accept": "application/json",
                },
                timeout=TOKEN_REQUEST_TIMEOUT,
                follow_redirects=False,
            )
        except httpx.RequestError:
            raise GoogleTokenExchangeError("Google token endpoint request failed") from None

        if response.status_code != 200:
            raise GoogleTokenExchangeError("Google token exchange failed")

        try:
            payload = response.json()
        except ValueError:
            raise GoogleTokenExchangeError("Invalid Google token response") from None

        return _parse_token_response(
            payload,
            requested_at,
        )
