import sqlalchemy as sa

from alembic import op

revision = "0005_create_oauth_transactions"
down_revision = "0004_create_oauth_credentials"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "oauth_transactions",
        sa.Column(
            "state_digest",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "browser_session_digest",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "nonce_digest",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "encrypted_code_verifier",
            sa.Text(),
            nullable=False,
        ),
        sa.Column(
            "purpose",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "initiating_user_id",
            sa.Uuid(),
            nullable=True,
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint(
            "state_digest",
            name=op.f("pk_oauth_transactions"),
        ),
        sa.ForeignKeyConstraint(
            ["initiating_user_id"],
            ["users.id"],
            name=op.f("fk_oauth_transactions_initiating_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "purpose IN ('sign_in', 'gmail_read', 'gmail_send', 'calendar_events')",
            name=op.f("ck_oauth_transactions_purpose_supported"),
        ),
        sa.CheckConstraint(
            "(purpose = 'sign_in' AND initiating_user_id IS NULL) OR "
            "(purpose <> 'sign_in' AND initiating_user_id IS NOT NULL)",
            name=op.f("ck_oauth_transactions_purpose_user_binding"),
        ),
        sa.CheckConstraint(
            "length(state_digest) = 64 AND "
            "length(browser_session_digest) = 64 AND "
            "length(nonce_digest) = 64",
            name=op.f("ck_oauth_transactions_digest_length"),
        ),
        sa.CheckConstraint(
            "length(encrypted_code_verifier) > 0",
            name=op.f("ck_oauth_transactions_verifier_not_empty"),
        ),
    )

    op.create_index(
        op.f("ix_oauth_transactions_initiating_user_id"),
        "oauth_transactions",
        ["initiating_user_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_oauth_transactions_expires_at"),
        "oauth_transactions",
        ["expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_oauth_transactions_expires_at"),
        table_name="oauth_transactions",
    )

    op.drop_index(
        op.f("ix_oauth_transactions_initiating_user_id"),
        table_name="oauth_transactions",
    )

    op.drop_table("oauth_transactions")
