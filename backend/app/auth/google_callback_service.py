from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.auth.google_account_service import GoogleAccountService
from app.auth.google_identity import GoogleIdentityVerifier
from app.auth.google_oauth import GoogleOAuthError, GoogleOAuthPurpose
from app.auth.google_scopes import validate_google_scopes
from app.auth.google_token_client import GoogleTokenClient
from app.core.encryption import TokenCipher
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
    ) -> GoogleOAuthCallbackResult:
        transaction = self._consume_transaction(
            state=state,
            browser_session_id=browser_session_id,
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

            validate_google_scopes(
                purpose=transaction.purpose,
                granted_scopes=tokens.granted_scopes,
            )

            with self._session_factory() as session:
                account_service = GoogleAccountService(session)

                result = account_service.sign_in(identity)

                session.commit()

            return GoogleOAuthCallbackResult(
                purpose=transaction.purpose,
                user_id=result.user_id,
                connected_account_id=result.connected_account_id,
                is_new_user=result.is_new_user,
            )

        except GoogleOAuthError:
            raise GoogleOAuthCallbackError("Google OAuth callback failed") from None

    def _consume_transaction(
        self,
        *,
        state: str,
        browser_session_id: str,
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
                    initiating_user_id=None,
                )

                if transaction is None:
                    raise GoogleOAuthCallbackError("Invalid or expired OAuth transaction")

                session.commit()

                return transaction

        except OAuthTransactionError:
            raise GoogleOAuthCallbackError("Invalid or expired OAuth transaction") from None
