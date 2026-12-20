import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.auth.google_oauth import (
    AUTHORIZATION_TTL,
    GoogleAuthorizationRequest,
    GoogleOAuthPurpose,
)
from app.core.encryption import TokenCipher, TokenEncryptionError
from app.models.oauth_transaction import OAuthTransaction

DEFAULT_CLEANUP_BATCH_SIZE = 500
MAX_CLEANUP_BATCH_SIZE = 1000


class OAuthTransactionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ConsumedOAuthTransaction:
    purpose: GoogleOAuthPurpose
    nonce_digest: str
    code_verifier: SecretStr = field(repr=False)
    initiating_user_id: UUID | None
    expires_at: datetime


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

    def _decrypt_verifier(
        self,
        transaction: OAuthTransaction,
    ) -> SecretStr:
        try:
            decrypted = self._cipher.decrypt(
                transaction.encrypted_code_verifier,
            )

            payload = json.loads(decrypted.get_secret_value())
        except (TokenEncryptionError, json.JSONDecodeError):
            raise OAuthTransactionError("Invalid encrypted OAuth transaction payload") from None

        if not isinstance(payload, dict):
            raise OAuthTransactionError("Invalid encrypted OAuth transaction payload")

        verifier = payload.pop("code_verifier", None)

        if not isinstance(verifier, str) or not verifier.strip():
            raise OAuthTransactionError("Invalid encrypted OAuth transaction payload")

        expected_context = _transaction_context(transaction)

        if json.dumps(payload, sort_keys=True) != json.dumps(
            expected_context,
            sort_keys=True,
        ):
            raise OAuthTransactionError("OAuth transaction context mismatch")

        return SecretStr(verifier)

    def consume(
        self,
        *,
        state: str,
        browser_session_id: str,
        initiating_user_id: UUID | None = None,
    ) -> ConsumedOAuthTransaction | None:
        statement = (
            select(OAuthTransaction)
            .where(
                OAuthTransaction.state_digest == _digest(state),
                OAuthTransaction.browser_session_digest == _digest(browser_session_id),
                OAuthTransaction.initiating_user_id == initiating_user_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        transaction = self._session.scalar(statement)

        if transaction is None:
            return None

        if transaction.expires_at <= datetime.now(UTC):
            return None

        verifier = self._decrypt_verifier(transaction)

        consumed = ConsumedOAuthTransaction(
            purpose=GoogleOAuthPurpose(transaction.purpose),
            nonce_digest=transaction.nonce_digest,
            code_verifier=verifier,
            initiating_user_id=transaction.initiating_user_id,
            expires_at=transaction.expires_at,
        )

        self._session.delete(transaction)
        self._session.flush()

        return consumed

    def delete_expired(
        self,
        *,
        limit: int = DEFAULT_CLEANUP_BATCH_SIZE,
    ) -> int:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_CLEANUP_BATCH_SIZE
        ):
            raise OAuthTransactionError("Invalid OAuth transaction cleanup batch size")

        expired_statement = (
            select(OAuthTransaction.state_digest)
            .where(
                OAuthTransaction.expires_at <= datetime.now(UTC),
            )
            .order_by(
                OAuthTransaction.expires_at,
                OAuthTransaction.state_digest,
            )
            .limit(limit)
            .with_for_update(skip_locked=True)
        )

        expired_digests = self._session.scalars(
            expired_statement,
        ).all()

        if not expired_digests:
            return 0

        delete_statement = (
            delete(OAuthTransaction)
            .where(
                OAuthTransaction.state_digest.in_(expired_digests),
            )
            .returning(OAuthTransaction.state_digest)
            .execution_options(synchronize_session="fetch")
        )

        deleted_digests = self._session.scalars(
            delete_statement,
        ).all()

        return len(deleted_digests)
