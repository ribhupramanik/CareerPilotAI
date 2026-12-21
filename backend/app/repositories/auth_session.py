import hashlib
import re
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.auth_session import AuthSession

AUTH_SESSION_TTL = timedelta(hours=24)
SESSION_TOKEN_BYTES = 32
SESSION_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")
MAX_CLEANUP_BATCH_SIZE = 1000


@dataclass(frozen=True, slots=True)
class CreatedAuthSession:
    token: SecretStr = field(repr=False)
    user_id: UUID
    expires_at: datetime


def _digest_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validated_token_digest(token: str | None) -> str | None:
    if not isinstance(token, str) or SESSION_TOKEN_PATTERN.fullmatch(token) is None:
        return None

    return _digest_token(token)


class AuthSessionRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        *,
        user_id: UUID,
    ) -> CreatedAuthSession:
        token = secrets.token_urlsafe(SESSION_TOKEN_BYTES)

        expires_at = datetime.now(UTC) + AUTH_SESSION_TTL

        record = AuthSession(
            token_digest=_digest_token(token),
            user_id=user_id,
            expires_at=expires_at,
        )

        self._session.add(record)
        self._session.flush()

        return CreatedAuthSession(
            token=SecretStr(token),
            user_id=user_id,
            expires_at=expires_at,
        )

    def get_user_id(
        self,
        *,
        token: str | None,
    ) -> UUID | None:
        token_digest = _validated_token_digest(token)

        if token_digest is None:
            return None

        statement = select(AuthSession.user_id).where(
            AuthSession.token_digest == token_digest,
            AuthSession.expires_at > datetime.now(UTC),
        )

        return self._session.scalar(statement)

    def revoke(
        self,
        *,
        token: str | None,
    ) -> bool:
        token_digest = _validated_token_digest(token)

        if token_digest is None:
            return False

        statement = (
            delete(AuthSession)
            .where(AuthSession.token_digest == token_digest)
            .returning(AuthSession.token_digest)
            .execution_options(synchronize_session="fetch")
        )

        deleted_digest = self._session.execute(statement).scalar_one_or_none()

        return deleted_digest is not None

    def delete_expired(
        self,
        *,
        limit: int = 500,
    ) -> int:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_CLEANUP_BATCH_SIZE
        ):
            raise ValueError("Cleanup batch size must be between 1 and 1000")

        expired_sessions = (
            select(AuthSession.token_digest)
            .where(AuthSession.expires_at <= datetime.now(UTC))
            .order_by(
                AuthSession.expires_at,
                AuthSession.token_digest,
            )
            .limit(limit)
            .with_for_update(skip_locked=True)
        )

        statement = (
            delete(AuthSession)
            .where(AuthSession.token_digest.in_(expired_sessions))
            .returning(AuthSession.token_digest)
            .execution_options(synchronize_session="fetch")
        )

        deleted_digests = self._session.scalars(statement).all()

        return len(deleted_digests)
