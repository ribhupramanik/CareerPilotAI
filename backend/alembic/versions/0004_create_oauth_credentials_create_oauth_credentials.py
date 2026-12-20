import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0004_create_oauth_credentials"
down_revision = "0003_create_connected_accounts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "oauth_credentials",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "connected_account_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "encrypted_access_token",
            sa.Text(),
            nullable=False,
        ),
        sa.Column(
            "encrypted_refresh_token",
            sa.Text(),
            nullable=True,
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "refresh_token_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "granted_scopes",
            postgresql.ARRAY(sa.Text()),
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
            name=op.f("pk_oauth_credentials"),
        ),
        sa.ForeignKeyConstraint(
            ["connected_account_id"],
            ["connected_accounts.id"],
            name=op.f("fk_oauth_credentials_connected_account_id_connected_accounts"),
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "connected_account_id",
            name=op.f("uq_oauth_credentials_connected_account_id"),
        ),
        sa.CheckConstraint(
            "length(encrypted_access_token) > 0",
            name=op.f("ck_oauth_credentials_access_token_not_empty"),
        ),
        sa.CheckConstraint(
            "encrypted_refresh_token IS NULL OR length(encrypted_refresh_token) > 0",
            name=op.f("ck_oauth_credentials_refresh_token_not_empty"),
        ),
        sa.CheckConstraint(
            "refresh_token_expires_at IS NULL OR encrypted_refresh_token IS NOT NULL",
            name=op.f("ck_oauth_credentials_refresh_expiry_requires_token"),
        ),
    )


def downgrade() -> None:
    op.drop_table("oauth_credentials")
