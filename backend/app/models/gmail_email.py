from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class GmailEmail(Base):
    __tablename__ = "gmail_emails"

    __table_args__ = (
        UniqueConstraint(
            "connected_account_id",
            "gmail_message_id",
            name="uq_gmail_emails_account_message",
        ),
        CheckConstraint(
            "length(gmail_message_id) > 0",
            name="message_id_not_empty",
        ),
        CheckConstraint(
            "length(gmail_thread_id) > 0",
            name="thread_id_not_empty",
        ),
        CheckConstraint(
            "length(encrypted_content) > 0",
            name="encrypted_content_not_empty",
        ),
        Index(
            "ix_gmail_emails_account_received_at",
            "connected_account_id",
            "received_at",
        ),
        Index(
            "ix_gmail_emails_account_thread",
            "connected_account_id",
            "gmail_thread_id",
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
        nullable=False,
    )

    gmail_message_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    gmail_thread_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    encrypted_content: Mapped[str] = mapped_column(
        Text,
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
