from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.oauth_encryption import OAuthTokenCipher
from app.models import ConnectedAccount, OAuthCredential


@dataclass(frozen=True, slots=True)
class OAuthCredentialData:
    id: UUID
    account_id: UUID
    access_token: SecretStr
    refresh_token: SecretStr | None
    expires_at: datetime
    refresh_token_expires_at: datetime | None
    granted_scopes: tuple[str, ...]


class OAuthCredentialRepository:
    def __init__(
        self,
        session: Session,
        cipher: OAuthTokenCipher,
    ) -> None:
        self._session = session
        self._cipher = cipher

    def _lock_owned_account(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> bool:
        statement = (
            select(ConnectedAccount.id)
            .where(
                ConnectedAccount.id == account_id,
                ConnectedAccount.user_id == user_id,
            )
            .with_for_update()
        )

        return self._session.execute(statement).scalar_one_or_none() is not None

    def _find_owned_credential(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> OAuthCredential | None:
        statement = (
            select(OAuthCredential)
            .join(
                ConnectedAccount,
                ConnectedAccount.id == OAuthCredential.connected_account_id,
            )
            .where(
                ConnectedAccount.id == account_id,
                ConnectedAccount.user_id == user_id,
            )
            .execution_options(populate_existing=True)
        )

        return self._session.execute(statement).scalar_one_or_none()

    def save(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        access_token: SecretStr,
        expires_at: datetime,
        granted_scopes: list[str],
        refresh_token: SecretStr | None = None,
        refresh_token_expires_at: datetime | None = None,
    ) -> UUID | None:
        if not self._lock_owned_account(
            user_id=user_id,
            account_id=account_id,
        ):
            return None

        if expires_at.utcoffset() is None:
            raise ValueError("Access token expiry must be timezone-aware")

        if refresh_token_expires_at is not None:
            if refresh_token is None:
                raise ValueError("Refresh token expiry requires a refresh token")

            if refresh_token_expires_at.utcoffset() is None:
                raise ValueError("Refresh token expiry must be timezone-aware")

        encrypted_access_token = self._cipher.encrypt(
            user_id=user_id,
            account_id=account_id,
            purpose="access",
            token=access_token,
        )

        encrypted_refresh_token = None

        if refresh_token is not None:
            encrypted_refresh_token = self._cipher.encrypt(
                user_id=user_id,
                account_id=account_id,
                purpose="refresh",
                token=refresh_token,
            )

        credential = self._find_owned_credential(
            user_id=user_id,
            account_id=account_id,
        )

        if credential is None:
            credential = OAuthCredential(
                connected_account_id=account_id,
                encrypted_refresh_token=None,
                refresh_token_expires_at=None,
            )

            self._session.add(credential)

        credential.encrypted_access_token = encrypted_access_token

        credential.expires_at = expires_at
        credential.granted_scopes = list(granted_scopes)

        if refresh_token is not None:
            credential.encrypted_refresh_token = encrypted_refresh_token

            credential.refresh_token_expires_at = refresh_token_expires_at

        self._session.flush()

        return credential.id

    def get_credentials(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> OAuthCredentialData | None:
        credential = self._find_owned_credential(
            user_id=user_id,
            account_id=account_id,
        )

        if credential is None:
            return None

        access_token = self._cipher.decrypt(
            user_id=user_id,
            account_id=account_id,
            purpose="access",
            ciphertext=credential.encrypted_access_token,
        )

        refresh_token = None

        if credential.encrypted_refresh_token is not None:
            refresh_token = self._cipher.decrypt(
                user_id=user_id,
                account_id=account_id,
                purpose="refresh",
                ciphertext=credential.encrypted_refresh_token,
            )

        return OAuthCredentialData(
            id=credential.id,
            account_id=credential.connected_account_id,
            access_token=access_token,
            refresh_token=refresh_token,
            expires_at=credential.expires_at,
            refresh_token_expires_at=(credential.refresh_token_expires_at),
            granted_scopes=tuple(credential.granted_scopes),
        )

    def get_credentials_for_update(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> OAuthCredentialData | None:
        if not self._lock_owned_account(
            user_id=user_id,
            account_id=account_id,
        ):
            return None

        return self.get_credentials(
            user_id=user_id,
            account_id=account_id,
        )

    def delete(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
    ) -> bool:
        if not self._lock_owned_account(
            user_id=user_id,
            account_id=account_id,
        ):
            return False

        credential = self._find_owned_credential(
            user_id=user_id,
            account_id=account_id,
        )

        if credential is None:
            return False

        self._session.delete(credential)
        self._session.flush()

        return True
