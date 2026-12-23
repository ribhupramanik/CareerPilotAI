from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

SUPPORTED_SOURCE_CATEGORIES = (
    "('application_acknowledgement', "
    "'application_update', "
    "'interview_invitation', "
    "'interview_update', "
    "'assessment', "
    "'rejection', "
    "'offer')"
)


class GmailApplicationProposal(Base):
    __tablename__ = "gmail_application_proposals"

    __table_args__ = (
        CheckConstraint(
            "length(btrim(encrypted_proposal)) > 0",
            name="encrypted_proposal_not_empty",
        ),
        CheckConstraint(
            f"source_category IN {SUPPORTED_SOURCE_CATEGORIES}",
            name="source_category_supported",
        ),
        CheckConstraint(
            "source_review_status IN ('pending', 'reviewed')",
            name="source_review_status_supported",
        ),
        CheckConstraint(
            "(source_review_status <> 'pending' "
            "OR source_reviewed_at IS NULL) "
            "AND "
            "(source_review_status <> 'reviewed' "
            "OR source_reviewed_at IS NOT NULL)",
            name="source_review_state_consistent",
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
        CheckConstraint(
            "length(btrim(validator_version)) > 0",
            name="validator_version_not_empty",
        ),
        Index(
            "ix_gmail_application_proposals_extracted_at_email",
            "extracted_at",
            "gmail_email_id",
        ),
    )

    gmail_email_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "gmail_email_classifications.gmail_email_id",
            ondelete="CASCADE",
        ),
        primary_key=True,
        nullable=False,
    )

    encrypted_proposal: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    source_category: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    source_review_status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
    )

    source_reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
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

    validator_version: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    extracted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
