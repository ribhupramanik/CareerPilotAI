from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth.google_oauth import (
    PURPOSE_SCOPES,
    GoogleOAuthError,
    GoogleOAuthPurpose,
)
from app.auth.google_token_client import (
    GoogleRefreshTokenRejectedError,
    GoogleTokenClient,
    GoogleTokenRefreshError,
)
from app.core.encryption import TokenCipher, TokenEncryptionError
from app.core.oauth_encryption import OAuthTokenCipher
from app.repositories.oauth_credential import OAuthCredentialRepository

ACCESS_TOKEN_REFRESH_BUFFER = timedelta(seconds=60)


class GoogleCredentialError(GoogleOAuthError):
    pass


class GoogleReconnectRequiredError(GoogleCredentialError):
    pass


class GooglePermissionRequiredError(GoogleCredentialError):
    pass


class GoogleCredentialService:
    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        token_cipher: TokenCipher,
        token_client: GoogleTokenClient,
    ) -> None:
        self._session_factory = session_factory
        self._cipher = OAuthTokenCipher(token_cipher)
        self._token_client = token_client

    def get_access_token(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        purpose: GoogleOAuthPurpose | str,
    ) -> SecretStr:
        required_scope = self._get_required_scope(purpose)

        try:
            with self._session_factory() as session:
                repository = OAuthCredentialRepository(
                    session,
                    self._cipher,
                )

                credentials = repository.get_credentials_for_update(
                    user_id=user_id,
                    account_id=account_id,
                )

                if credentials is None:
                    raise GoogleReconnectRequiredError("Google account connection is required")

                if required_scope not in credentials.granted_scopes:
                    raise GooglePermissionRequiredError(
                        "Required Google permission has not been granted"
                    )

                now = datetime.now(UTC)

                if credentials.expires_at > now + ACCESS_TOKEN_REFRESH_BUFFER:
                    return credentials.access_token

                if credentials.refresh_token is None:
                    raise GoogleReconnectRequiredError("Google account must be reconnected")

                if (
                    credentials.refresh_token_expires_at is not None
                    and credentials.refresh_token_expires_at <= now
                ):
                    raise GoogleReconnectRequiredError("Google refresh token has expired")

                refreshed = self._token_client.refresh_access_token(
                    refresh_token=credentials.refresh_token,
                )

                refresh_token = refreshed.refresh_token

                if refresh_token is None and refreshed.refresh_token_expires_at is not None:
                    refresh_token = credentials.refresh_token

                credential_id = repository.save(
                    user_id=user_id,
                    account_id=account_id,
                    access_token=refreshed.access_token,
                    expires_at=refreshed.expires_at,
                    granted_scopes=list(refreshed.granted_scopes),
                    refresh_token=refresh_token,
                    refresh_token_expires_at=(refreshed.refresh_token_expires_at),
                )

                if credential_id is None:
                    raise GoogleCredentialError("Unable to persist refreshed Google credentials")

                session.commit()

        except GoogleRefreshTokenRejectedError:
            raise GoogleReconnectRequiredError("Google account must be reconnected") from None

        except GoogleTokenRefreshError:
            raise GoogleCredentialError("Unable to refresh Google access token") from None

        except (SQLAlchemyError, TokenEncryptionError):
            raise GoogleCredentialError("Unable to manage Google credentials") from None

        if required_scope not in refreshed.granted_scopes:
            raise GooglePermissionRequiredError("Required Google permission has not been granted")

        if refreshed.expires_at <= datetime.now(UTC):
            raise GoogleCredentialError("Refreshed Google access token has expired")

        return refreshed.access_token

    @staticmethod
    def _get_required_scope(
        purpose: GoogleOAuthPurpose | str,
    ) -> str:
        try:
            resolved_purpose = GoogleOAuthPurpose(purpose)

        except ValueError:
            raise GoogleCredentialError("Unsupported Google credential purpose") from None

        if resolved_purpose == GoogleOAuthPurpose.SIGN_IN:
            raise GoogleCredentialError("Unsupported Google credential purpose")

        return PURPOSE_SCOPES[resolved_purpose][-1]
