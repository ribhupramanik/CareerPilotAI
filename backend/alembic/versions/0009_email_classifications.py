import sqlalchemy as sa

from alembic import op

revision = "0009_email_classifications"
down_revision = "0008_create_gmail_emails"
branch_labels = None
depends_on = None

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


def upgrade() -> None:
    op.create_table(
        "gmail_email_classifications",
        sa.Column(
            "gmail_email_id",
            sa.Uuid(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "predicted_category",
            sa.String(length=32),
            nullable=False,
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
            "review_status",
            sa.String(length=16),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column(
            "classified_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "reviewed_category",
            sa.String(length=32),
            nullable=True,
        ),
        sa.Column(
            "reviewed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.PrimaryKeyConstraint(
            "gmail_email_id",
            name=op.f("pk_gmail_email_classifications"),
        ),
        sa.ForeignKeyConstraint(
            ["gmail_email_id"],
            ["gmail_emails.id"],
            name=op.f("fk_gmail_email_classifications_gmail_email_id_gmail_emails"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            f"predicted_category IN {SUPPORTED_CATEGORIES}",
            name=op.f("ck_gmail_email_classifications_predicted_category_supported"),
        ),
        sa.CheckConstraint(
            f"reviewed_category IS NULL OR reviewed_category IN {SUPPORTED_CATEGORIES}",
            name=op.f("ck_gmail_email_classifications_reviewed_category_supported"),
        ),
        sa.CheckConstraint(
            "review_status IN ('pending', 'reviewed')",
            name=op.f("ck_gmail_email_classifications_review_status_supported"),
        ),
        sa.CheckConstraint(
            "(review_status <> 'pending' OR "
            "(reviewed_category IS NULL AND reviewed_at IS NULL)) "
            "AND "
            "(review_status <> 'reviewed' OR "
            "(reviewed_category IS NOT NULL "
            "AND reviewed_at IS NOT NULL))",
            name=op.f("ck_gmail_email_classifications_review_state_consistent"),
        ),
        sa.CheckConstraint(
            "length(btrim(model_name)) > 0",
            name=op.f("ck_gmail_email_classifications_model_name_not_empty"),
        ),
        sa.CheckConstraint(
            "length(btrim(prompt_version)) > 0",
            name=op.f("ck_gmail_email_classifications_prompt_version_not_empty"),
        ),
        sa.CheckConstraint(
            "prompt_sha256 ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_gmail_email_classifications_prompt_sha256_format"),
        ),
    )

    op.create_index(
        "ix_gmail_email_classifications_review_status_classified_at",
        "gmail_email_classifications",
        ["review_status", "classified_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_gmail_email_classifications_review_status_classified_at",
        table_name="gmail_email_classifications",
    )

    op.drop_table("gmail_email_classifications")
