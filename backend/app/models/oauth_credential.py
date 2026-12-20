from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class OAuthCredential(Base):
    __tablename__ = "oauth_credentials"

    __table_args__ = (
        CheckConstraint(
            "length(encrypted_access_token) > 0",
            name="access_token_not_empty",
        ),
        CheckConstraint(
            "encrypted_refresh_token IS NULL OR length(encrypted_refresh_token) > 0",
            name="refresh_token_not_empty",
        ),
        CheckConstraint(
            "refresh_token_expires_at IS NULL OR encrypted_refresh_token IS NOT NULL",
            name="refresh_expiry_requires_token",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4,
    )

    connected_account_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "connected_accounts.id",
            ondelete="CASCADE",
        ),
        unique=True,
        nullable=False,
    )

    encrypted_access_token: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    encrypted_refresh_token: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    refresh_token_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    granted_scopes: Mapped[list[str]] = mapped_column(
        ARRAY(Text()),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
