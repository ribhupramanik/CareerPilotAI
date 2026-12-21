from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.auth.google_account_service import GoogleAccountService
from app.auth.google_identity import GoogleIdentityVerifier
from app.auth.google_oauth import GoogleOAuthError, GoogleOAuthPurpose
from app.auth.google_scopes import validate_google_scopes
from app.auth.google_token_client import (
    GoogleTokenClient,
    GoogleTokenResponse,
)
from app.core.encryption import TokenCipher, TokenEncryptionError
from app.core.oauth_encryption import OAuthTokenCipher
from app.repositories.oauth_credential import OAuthCredentialRepository
from app.repositories.oauth_transaction import (
    ConsumedOAuthTransaction,
    OAuthTransactionError,
    OAuthTransactionRepository,
)


class GoogleOAuthCallbackError(GoogleOAuthError):
    pass


@dataclass(frozen=True, slots=True)
class GoogleOAuthCallbackResult:
    purpose: GoogleOAuthPurpose
    user_id: UUID
    connected_account_id: UUID
    is_new_user: bool
    is_new_account: bool


class GoogleOAuthCallbackService:
    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        token_cipher: TokenCipher,
        token_client: GoogleTokenClient,
        identity_verifier: GoogleIdentityVerifier,
    ) -> None:
        self._session_factory = session_factory
        self._token_cipher = token_cipher
        self._token_client = token_client
        self._identity_verifier = identity_verifier

    def complete_callback(
        self,
        *,
        state: str,
        browser_session_id: str,
        code: SecretStr,
        initiating_user_id: UUID | None = None,
    ) -> GoogleOAuthCallbackResult:
        transaction = self._consume_transaction(
            state=state,
            browser_session_id=browser_session_id,
            initiating_user_id=initiating_user_id,
        )

        try:
            tokens = self._token_client.exchange_code(
                code=code,
                code_verifier=transaction.code_verifier,
            )

            identity = self._identity_verifier.verify(
                id_token=tokens.id_token,
                expected_nonce_digest=transaction.nonce_digest,
            )

            granted_scopes = validate_google_scopes(
                purpose=transaction.purpose,
                granted_scopes=tokens.granted_scopes,
            )

            with self._session_factory() as session:
                account_service = GoogleAccountService(session)

                if transaction.initiating_user_id is None:
                    sign_in_result = account_service.sign_in(identity)

                    result = GoogleOAuthCallbackResult(
                        purpose=transaction.purpose,
                        user_id=sign_in_result.user_id,
                        connected_account_id=(sign_in_result.connected_account_id),
                        is_new_user=sign_in_result.is_new_user,
                        is_new_account=sign_in_result.is_new_user,
                    )

                else:
                    link_result = account_service.link_account(
                        user_id=transaction.initiating_user_id,
                        identity=identity,
                    )

                    self._save_integration_credentials(
                        session,
                        user_id=link_result.user_id,
                        account_id=link_result.connected_account_id,
                        tokens=tokens,
                        granted_scopes=granted_scopes,
                    )

                    result = GoogleOAuthCallbackResult(
                        purpose=transaction.purpose,
                        user_id=link_result.user_id,
                        connected_account_id=(link_result.connected_account_id),
                        is_new_user=False,
                        is_new_account=link_result.is_new_account,
                    )

                session.commit()

            return result

        except (GoogleOAuthError, TokenEncryptionError):
            raise GoogleOAuthCallbackError("Google OAuth callback failed") from None

    def cancel_callback(
        self,
        *,
        state: str,
        browser_session_id: str,
        initiating_user_id: UUID | None = None,
    ) -> None:
        self._consume_transaction(
            state=state,
            browser_session_id=browser_session_id,
            initiating_user_id=initiating_user_id,
        )

    def _consume_transaction(
        self,
        *,
        state: str,
        browser_session_id: str,
        initiating_user_id: UUID | None,
    ) -> ConsumedOAuthTransaction:
        try:
            with self._session_factory() as session:
                repository = OAuthTransactionRepository(
                    session,
                    self._token_cipher,
                )

                transaction = repository.consume(
                    state=state,
                    browser_session_id=browser_session_id,
                    initiating_user_id=initiating_user_id,
                )

                if transaction is None:
                    raise GoogleOAuthCallbackError("Invalid or expired OAuth transaction")

                session.commit()

                return transaction

        except OAuthTransactionError:
            raise GoogleOAuthCallbackError("Invalid or expired OAuth transaction") from None

    def _save_integration_credentials(
        self,
        session: Session,
        *,
        user_id: UUID,
        account_id: UUID,
        tokens: GoogleTokenResponse,
        granted_scopes: tuple[str, ...],
    ) -> None:
        repository = OAuthCredentialRepository(
            session,
            OAuthTokenCipher(self._token_cipher),
        )

        if tokens.refresh_token is None:
            existing = repository.get_credentials(
                user_id=user_id,
                account_id=account_id,
            )

            if existing is None or existing.refresh_token is None:
                raise GoogleOAuthError("Google integration requires a refresh token")

            if (
                existing.refresh_token_expires_at is not None
                and existing.refresh_token_expires_at <= datetime.now(UTC)
            ):
                raise GoogleOAuthError("Google integration refresh token has expired")

        credential_id = repository.save(
            user_id=user_id,
            account_id=account_id,
            access_token=tokens.access_token,
            expires_at=tokens.expires_at,
            granted_scopes=list(granted_scopes),
            refresh_token=tokens.refresh_token,
            refresh_token_expires_at=tokens.refresh_token_expires_at,
        )

        if credential_id is None:
            raise GoogleOAuthError("Unable to persist Google integration credentials")
