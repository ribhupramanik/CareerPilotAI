from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class OAuthTransaction(Base):
    __tablename__ = "oauth_transactions"

    __table_args__ = (
        CheckConstraint(
            "purpose IN ('sign_in', 'gmail_read', 'gmail_send', 'calendar_events')",
            name="purpose_supported",
        ),
        CheckConstraint(
            "(purpose = 'sign_in' AND initiating_user_id IS NULL) OR "
            "(purpose <> 'sign_in' AND initiating_user_id IS NOT NULL)",
            name="purpose_user_binding",
        ),
        CheckConstraint(
            "length(state_digest) = 64 AND "
            "length(browser_session_digest) = 64 AND "
            "length(nonce_digest) = 64",
            name="digest_length",
        ),
        CheckConstraint(
            "length(encrypted_code_verifier) > 0",
            name="verifier_not_empty",
        ),
    )

    state_digest: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        nullable=False,
    )

    browser_session_digest: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    nonce_digest: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    encrypted_code_verifier: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    purpose: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    initiating_user_id: Mapped[UUID | None] = mapped_column(
        Uuid,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
