from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ConnectedAccount
from app.models.login_identity import LoginIdentity
from app.models.oauth_credential import OAuthCredential


@dataclass(frozen=True, slots=True)
class ConnectedGoogleAccountData:
    id: UUID
    email: str
    provider: str
    is_login_identity: bool
    granted_scopes: tuple[str, ...]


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

    def list_google_accounts(
        self,
        *,
        user_id: UUID,
    ) -> list[ConnectedGoogleAccountData]:
        statement = (
            select(
                ConnectedAccount.id,
                ConnectedAccount.email,
                ConnectedAccount.provider,
                LoginIdentity.connected_account_id.is_not(None).label("is_login_identity"),
                OAuthCredential.granted_scopes,
            )
            .select_from(ConnectedAccount)
            .outerjoin(
                LoginIdentity,
                LoginIdentity.connected_account_id == ConnectedAccount.id,
            )
            .outerjoin(
                OAuthCredential,
                OAuthCredential.connected_account_id == ConnectedAccount.id,
            )
            .where(
                ConnectedAccount.user_id == user_id,
                ConnectedAccount.provider == "google",
            )
            .order_by(
                ConnectedAccount.email,
                ConnectedAccount.id,
            )
        )

        records = self._session.execute(statement).all()

        return [
            ConnectedGoogleAccountData(
                id=record.id,
                email=record.email,
                provider=record.provider,
                is_login_identity=record.is_login_identity,
                granted_scopes=tuple(record.granted_scopes or ()),
            )
            for record in records
        ]
