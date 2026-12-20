from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, ForeignKey, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class LoginIdentity(Base):
    __tablename__ = "login_identities"

    connected_account_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey(
            "connected_accounts.id",
            ondelete="CASCADE",
        ),
        primary_key=True,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
