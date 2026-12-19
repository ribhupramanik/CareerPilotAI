from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ConnectedAccount


class ConnectedAccountRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        *,
        user_id: UUID,
        provider: str,
        provider_subject: str,
        email: str,
    ) -> ConnectedAccount:
        account = ConnectedAccount(
            user_id=user_id,
            provider=provider,
            provider_subject=provider_subject,
            email=email,
        )

        self._session.add(account)
        self._session.flush()

        return account

    def get_by_id(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> ConnectedAccount | None:
        statement = select(ConnectedAccount).where(
            ConnectedAccount.id == account_id,
            ConnectedAccount.user_id == user_id,
        )

        return self._session.execute(statement).scalar_one_or_none()

    def list_by_user(
        self,
        *,
        user_id: UUID,
    ) -> list[ConnectedAccount]:
        statement = (
            select(ConnectedAccount)
            .where(ConnectedAccount.user_id == user_id)
            .order_by(
                ConnectedAccount.email,
                ConnectedAccount.id,
            )
        )

        return list(self._session.scalars(statement).all())

    def get_by_provider_identity(
        self,
        *,
        provider: str,
        provider_subject: str,
    ) -> ConnectedAccount | None:
        statement = select(ConnectedAccount).where(
            ConnectedAccount.provider == provider,
            ConnectedAccount.provider_subject == provider_subject,
        )

        return self._session.execute(statement).scalar_one_or_none()

    def update_email(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        email: str,
    ) -> ConnectedAccount | None:
        account = self.get_by_id(
            user_id=user_id,
            account_id=account_id,
        )

        if account is None:
            return None

        account.email = email

        self._session.flush()

        return account

    def delete(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> bool:
        account = self.get_by_id(
            user_id=user_id,
            account_id=account_id,
        )

        if account is None:
            return False

        self._session.delete(account)
        self._session.flush()

        return True
