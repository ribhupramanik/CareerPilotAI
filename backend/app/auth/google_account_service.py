from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.google_identity import GoogleIdentity
from app.auth.google_oauth import GoogleOAuthError
from app.models.connected_account import ConnectedAccount
from app.models.login_identity import LoginIdentity
from app.models.user import User
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.user import UserRepository

GOOGLE_PROVIDER = "google"

REGISTRATION_CONFLICT_CONSTRAINTS = {
    "uq_users_email",
    "uq_connected_accounts_provider_subject",
}


class GoogleAccountError(GoogleOAuthError):
    pass


@dataclass(frozen=True, slots=True)
class GoogleSignInResult:
    user_id: UUID
    connected_account_id: UUID
    is_new_user: bool


@dataclass(frozen=True, slots=True)
class GoogleAccountLinkResult:
    user_id: UUID
    connected_account_id: UUID
    is_new_account: bool


class GoogleAccountService:
    def __init__(self, session: Session) -> None:
        self._session = session
        self._users = UserRepository(session)
        self._accounts = ConnectedAccountRepository(session)

    def _find_google_account(
        self,
        identity: GoogleIdentity,
    ) -> ConnectedAccount | None:
        return self._accounts.get_by_provider_identity(
            provider=GOOGLE_PROVIDER,
            provider_subject=identity.subject,
        )

    def _authenticate_existing_account(
        self,
        account: ConnectedAccount,
        identity: GoogleIdentity,
    ) -> GoogleSignInResult:
        locked_account = self._session.get(
            ConnectedAccount,
            account.id,
            populate_existing=True,
            with_for_update=True,
        )

        if locked_account is None:
            raise GoogleAccountError("Google account is not authorized for sign-in")

        login_identity = self._session.get(
            LoginIdentity,
            locked_account.id,
            populate_existing=True,
            with_for_update=True,
        )

        if login_identity is None:
            raise GoogleAccountError("Google account is not authorized for sign-in")

        if locked_account.email != identity.email:
            updated_account = self._accounts.update_email(
                user_id=locked_account.user_id,
                account_id=locked_account.id,
                email=identity.email,
            )

            if updated_account is None:
                raise GoogleAccountError("Google account is not authorized for sign-in")

        return GoogleSignInResult(
            user_id=locked_account.user_id,
            connected_account_id=locked_account.id,
            is_new_user=False,
        )

    def _resolve_registration_conflict(
        self,
        identity: GoogleIdentity,
    ) -> GoogleSignInResult:
        account = self._find_google_account(identity)

        if account is None:
            raise GoogleAccountError("Google account is not authorized for sign-in")

        return self._authenticate_existing_account(
            account,
            identity,
        )

    def sign_in(
        self,
        identity: GoogleIdentity,
    ) -> GoogleSignInResult:
        existing_account = self._find_google_account(identity)

        if existing_account is not None:
            return self._authenticate_existing_account(
                existing_account,
                identity,
            )

        existing_user = self._users.get_by_email(
            identity.email,
        )

        if existing_user is not None:
            return self._resolve_registration_conflict(
                identity,
            )

        try:
            with self._session.begin_nested():
                user = self._users.create(
                    email=identity.email,
                    display_name=identity.display_name,
                )

                account = self._accounts.create(
                    user_id=user.id,
                    provider=GOOGLE_PROVIDER,
                    provider_subject=identity.subject,
                    email=identity.email,
                )

                login_identity = LoginIdentity(
                    connected_account_id=account.id,
                )

                self._session.add(login_identity)
                self._session.flush()

                result = GoogleSignInResult(
                    user_id=user.id,
                    connected_account_id=account.id,
                    is_new_user=True,
                )

        except IntegrityError as error:
            constraint_name = getattr(
                getattr(error.orig, "diag", None),
                "constraint_name",
                None,
            )

            if constraint_name not in REGISTRATION_CONFLICT_CONSTRAINTS:
                raise

            return self._resolve_registration_conflict(
                identity,
            )

        return result

    def _link_existing_account(
        self,
        account: ConnectedAccount,
        *,
        user_id: UUID,
        identity: GoogleIdentity,
    ) -> GoogleAccountLinkResult:
        locked_account = self._session.get(
            ConnectedAccount,
            account.id,
            populate_existing=True,
            with_for_update=True,
        )

        if locked_account is None or locked_account.user_id != user_id:
            raise GoogleAccountError("Google account cannot be linked")

        if locked_account.email != identity.email:
            updated_account = self._accounts.update_email(
                user_id=user_id,
                account_id=locked_account.id,
                email=identity.email,
            )

            if updated_account is None:
                raise GoogleAccountError("Google account cannot be linked")

        return GoogleAccountLinkResult(
            user_id=user_id,
            connected_account_id=locked_account.id,
            is_new_account=False,
        )

    def link_account(
        self,
        *,
        user_id: UUID,
        identity: GoogleIdentity,
    ) -> GoogleAccountLinkResult:
        user = self._session.get(
            User,
            user_id,
            populate_existing=True,
            with_for_update=True,
        )

        if user is None:
            raise GoogleAccountError("Google account cannot be linked")

        existing_account = self._find_google_account(
            identity,
        )

        if existing_account is not None:
            return self._link_existing_account(
                existing_account,
                user_id=user_id,
                identity=identity,
            )

        try:
            with self._session.begin_nested():
                account = self._accounts.create(
                    user_id=user_id,
                    provider=GOOGLE_PROVIDER,
                    provider_subject=identity.subject,
                    email=identity.email,
                )

                result = GoogleAccountLinkResult(
                    user_id=user_id,
                    connected_account_id=account.id,
                    is_new_account=True,
                )

        except IntegrityError as error:
            constraint_name = getattr(
                getattr(error.orig, "diag", None),
                "constraint_name",
                None,
            )

            if constraint_name != ("uq_connected_accounts_provider_subject"):
                raise

            existing_account = self._find_google_account(
                identity,
            )

            if existing_account is None:
                raise GoogleAccountError("Google account cannot be linked") from None

            return self._link_existing_account(
                existing_account,
                user_id=user_id,
                identity=identity,
            )

        return result
