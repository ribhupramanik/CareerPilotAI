import hashlib
import json
from datetime import UTC, datetime
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.auth.google_oauth import (
    AUTHORIZATION_TTL,
    GoogleAuthorizationRequest,
    GoogleOAuthPurpose,
)
from app.core.encryption import TokenCipher
from app.models.oauth_transaction import OAuthTransaction


class OAuthTransactionError(ValueError):
    pass


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _transaction_context(
    transaction: OAuthTransaction,
) -> dict[str, object]:
    return {
        "version": 1,
        "state_digest": transaction.state_digest,
        "browser_session_digest": transaction.browser_session_digest,
        "nonce_digest": transaction.nonce_digest,
        "purpose": transaction.purpose,
        "initiating_user_id": (
            str(transaction.initiating_user_id)
            if transaction.initiating_user_id is not None
            else None
        ),
        "expires_at": transaction.expires_at.astimezone(UTC).isoformat(),
    }


class OAuthTransactionRepository:
    def __init__(
        self,
        session: Session,
        cipher: TokenCipher,
    ) -> None:
        self._session = session
        self._cipher = cipher

    def create(
        self,
        authorization: GoogleAuthorizationRequest,
        *,
        browser_session_id: str,
        initiating_user_id: UUID | None = None,
    ) -> None:
        verifier = authorization.code_verifier.get_secret_value()

        if (
            not authorization.state.strip()
            or not authorization.nonce.strip()
            or not verifier.strip()
            or not browser_session_id.strip()
        ):
            raise OAuthTransactionError("OAuth transaction contains invalid authorization values")

        try:
            purpose = GoogleOAuthPurpose(authorization.purpose)
        except ValueError:
            raise OAuthTransactionError("Unsupported OAuth transaction purpose") from None

        is_sign_in = purpose == GoogleOAuthPurpose.SIGN_IN

        if is_sign_in != (initiating_user_id is None):
            raise OAuthTransactionError("Invalid OAuth transaction user binding")

        if authorization.expires_at.utcoffset() is None:
            raise OAuthTransactionError("OAuth transaction expiry must be timezone-aware")

        now = datetime.now(UTC)
        expires_at = authorization.expires_at.astimezone(UTC)

        if expires_at <= now or expires_at > now + AUTHORIZATION_TTL:
            raise OAuthTransactionError("Invalid OAuth transaction expiry")

        transaction = OAuthTransaction(
            state_digest=_digest(authorization.state),
            browser_session_digest=_digest(browser_session_id),
            nonce_digest=_digest(authorization.nonce),
            purpose=purpose.value,
            initiating_user_id=initiating_user_id,
            expires_at=expires_at,
        )

        payload = {
            **_transaction_context(transaction),
            "code_verifier": verifier,
        }

        transaction.encrypted_code_verifier = self._cipher.encrypt(
            SecretStr(
                json.dumps(
                    payload,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        )

        self._session.add(transaction)
        self._session.flush()
