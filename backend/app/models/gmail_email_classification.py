from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

SUPPORTED_CATEGORIES = (
    "('application_acknowledgement', "
    "'application_update', "
    "'interview_invitation', "
    "'interview_update', "
    "'assessment', "
    "'rejection', "
    "'offer', "
    "'recruiter_outreach', "
    "'other', "
    "'uncertain')"
)


class GmailEmailClassification(Base):
    __tablename__ = "gmail_email_classifications"

    __table_args__ = (
        CheckConstraint(
            f"predicted_category IN {SUPPORTED_CATEGORIES}",
            name="predicted_category_supported",
        ),
        CheckConstraint(
            f"reviewed_category IS NULL OR reviewed_category IN {SUPPORTED_CATEGORIES}",
            name="reviewed_category_supported",
        ),
        CheckConstraint(
            "review_status IN ('pending', 'reviewed')",
            name="review_status_supported",
        ),
        CheckConstraint(
            "(review_status <> 'pending' OR "
            "(reviewed_category IS NULL AND reviewed_at IS NULL)) "
            "AND "
            "(review_status <> 'reviewed' OR "
            "(reviewed_category IS NOT NULL "
            "AND reviewed_at IS NOT NULL))",
            name="review_state_consistent",
        ),
        CheckConstraint(
            "length(btrim(model_name)) > 0",
            name="model_name_not_empty",
        ),
        CheckConstraint(
            "length(btrim(prompt_version)) > 0",
            name="prompt_version_not_empty",
        ),
        CheckConstraint(
            "prompt_sha256 ~ '^[0-9a-f]{64}$'",
            name="prompt_sha256_format",
        ),
        Index(
            "ix_gmail_email_classifications_review_status_classified_at",
            "review_status",
            "classified_at",
        ),
    )

    gmail_email_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "gmail_emails.id",
            ondelete="CASCADE",
        ),
        primary_key=True,
        nullable=False,
    )

    predicted_category: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    model_name: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    prompt_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    prompt_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    review_status: Mapped[str] = mapped_column(
        String(16),
        server_default="pending",
        nullable=False,
    )

    classified_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    reviewed_category: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )

    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
