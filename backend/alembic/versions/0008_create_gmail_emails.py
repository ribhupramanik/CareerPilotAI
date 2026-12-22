import sqlalchemy as sa

from alembic import op

revision = "0008_create_gmail_emails"
down_revision = "0007_create_auth_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "gmail_emails",
        sa.Column(
            "id",
            sa.Uuid(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "connected_account_id",
            sa.Uuid(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "gmail_message_id",
            sa.String(length=255),
            nullable=False,
        ),
        sa.Column(
            "gmail_thread_id",
            sa.String(length=255),
            nullable=False,
        ),
        sa.Column(
            "received_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "encrypted_content",
            sa.Text(),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "id",
            name=op.f("pk_gmail_emails"),
        ),
        sa.ForeignKeyConstraint(
            ["connected_account_id"],
            ["connected_accounts.id"],
            name=op.f("fk_gmail_emails_connected_account_id_connected_accounts"),
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "connected_account_id",
            "gmail_message_id",
            name=op.f("uq_gmail_emails_account_message"),
        ),
        sa.CheckConstraint(
            "length(gmail_message_id) > 0",
            name=op.f("ck_gmail_emails_message_id_not_empty"),
        ),
        sa.CheckConstraint(
            "length(gmail_thread_id) > 0",
            name=op.f("ck_gmail_emails_thread_id_not_empty"),
        ),
        sa.CheckConstraint(
            "length(encrypted_content) > 0",
            name=op.f("ck_gmail_emails_encrypted_content_not_empty"),
        ),
    )

    op.create_index(
        op.f("ix_gmail_emails_account_received_at"),
        "gmail_emails",
        ["connected_account_id", "received_at"],
        unique=False,
    )

    op.create_index(
        op.f("ix_gmail_emails_account_thread"),
        "gmail_emails",
        ["connected_account_id", "gmail_thread_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_gmail_emails_account_thread"),
        table_name="gmail_emails",
    )

    op.drop_index(
        op.f("ix_gmail_emails_account_received_at"),
        table_name="gmail_emails",
    )

    op.drop_table("gmail_emails")
