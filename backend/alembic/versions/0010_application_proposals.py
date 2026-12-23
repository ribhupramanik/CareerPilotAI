import sqlalchemy as sa

from alembic import op

revision = "0010_application_proposals"
down_revision = "0009_email_classifications"
branch_labels = None
depends_on = None

SUPPORTED_SOURCE_CATEGORIES = (
    "('application_acknowledgement', "
    "'application_update', "
    "'interview_invitation', "
    "'interview_update', "
    "'assessment', "
    "'rejection', "
    "'offer')"
)


def upgrade() -> None:
    op.create_table(
        "gmail_application_proposals",
        sa.Column(
            "gmail_email_id",
            sa.Uuid(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "encrypted_proposal",
            sa.Text(),
            nullable=False,
        ),
        sa.Column(
            "source_category",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "source_review_status",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "source_reviewed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "model_name",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "prompt_version",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "prompt_sha256",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "validator_version",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "extracted_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "gmail_email_id",
            name=op.f("pk_gmail_application_proposals"),
        ),
        sa.ForeignKeyConstraint(
            ["gmail_email_id"],
            ["gmail_email_classifications.gmail_email_id"],
            name=op.f("fk_gmail_application_proposals_gmail_email_id_gmail_email_classifications"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "length(btrim(encrypted_proposal)) > 0",
            name=op.f("ck_gmail_application_proposals_encrypted_proposal_not_empty"),
        ),
        sa.CheckConstraint(
            f"source_category IN {SUPPORTED_SOURCE_CATEGORIES}",
            name=op.f("ck_gmail_application_proposals_source_category_supported"),
        ),
        sa.CheckConstraint(
            "source_review_status IN ('pending', 'reviewed')",
            name=op.f("ck_gmail_application_proposals_source_review_status_supported"),
        ),
        sa.CheckConstraint(
            "(source_review_status <> 'pending' "
            "OR source_reviewed_at IS NULL) "
            "AND "
            "(source_review_status <> 'reviewed' "
            "OR source_reviewed_at IS NOT NULL)",
            name=op.f("ck_gmail_application_proposals_source_review_state_consistent"),
        ),
        sa.CheckConstraint(
            "length(btrim(model_name)) > 0",
            name=op.f("ck_gmail_application_proposals_model_name_not_empty"),
        ),
        sa.CheckConstraint(
            "length(btrim(prompt_version)) > 0",
            name=op.f("ck_gmail_application_proposals_prompt_version_not_empty"),
        ),
        sa.CheckConstraint(
            "prompt_sha256 ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_gmail_application_proposals_prompt_sha256_format"),
        ),
        sa.CheckConstraint(
            "length(btrim(validator_version)) > 0",
            name=op.f("ck_gmail_application_proposals_validator_version_not_empty"),
        ),
    )

    op.create_index(
        "ix_gmail_application_proposals_extracted_at_email",
        "gmail_application_proposals",
        ["extracted_at", "gmail_email_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_gmail_application_proposals_extracted_at_email",
        table_name="gmail_application_proposals",
    )

    op.drop_table("gmail_application_proposals")
