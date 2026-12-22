from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.auth.google_credential_service import GoogleCredentialService
from app.auth.google_oauth import GoogleOAuthPurpose
from app.gmail.client import (
    GmailClient,
    GmailMessageNotFoundError,
)
from app.gmail.content import (
    GmailEmailContent,
    extract_email_content,
)
from app.gmail.encryption import (
    GmailContentCipher,
    GmailContentEncryptionError,
)
from app.repositories.gmail_email import GmailEmailRepository

DEFAULT_SYNC_PAGE_SIZE = 25
MAX_SYNC_PAGE_SIZE = 50
MAX_PAGE_TOKEN_LENGTH = 4096

JOB_EMAIL_QUERY = (
    "newer_than:90d {subject:application subject:interview "
    'subject:"thank you for applying" subject:assessment '
    "subject:recruitment}"
)


class GmailSyncError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class GmailSyncResult:
    listed_count: int
    created_count: int
    duplicate_count: int
    unavailable_count: int
    next_page_token: str | None = field(repr=False)


class GmailSyncService:
    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        credential_service: GoogleCredentialService,
        gmail_client: GmailClient,
        email_cipher: GmailContentCipher,
    ) -> None:
        self._session_factory = session_factory
        self._credential_service = credential_service
        self._gmail_client = gmail_client
        self._email_cipher = email_cipher

    def sync_page(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        page_token: str | None = None,
        page_size: int = DEFAULT_SYNC_PAGE_SIZE,
    ) -> GmailSyncResult:
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= MAX_SYNC_PAGE_SIZE
        ):
            raise GmailSyncError("Invalid Gmail synchronization page size")

        if page_token is not None and (
            not isinstance(page_token, str)
            or not page_token.strip()
            or len(page_token) > MAX_PAGE_TOKEN_LENGTH
        ):
            raise GmailSyncError("Invalid Gmail synchronization page token")

        access_token = self._credential_service.get_access_token(
            user_id=user_id,
            account_id=account_id,
            purpose=GoogleOAuthPurpose.GMAIL_READ,
        )

        page = self._gmail_client.list_messages(
            access_token=access_token,
            query=JOB_EMAIL_QUERY,
            page_token=page_token,
            max_results=page_size,
        )

        if len(page.messages) > page_size:
            raise GmailSyncError("Gmail page exceeds requested size")

        if page_token is not None and page.next_page_token == page_token:
            raise GmailSyncError("Gmail pagination did not advance")

        contents: list[GmailEmailContent] = []
        unavailable_count = 0

        for reference in page.messages:
            try:
                message = self._gmail_client.get_message(
                    access_token=access_token,
                    message_id=reference.id,
                )

            except GmailMessageNotFoundError:
                unavailable_count += 1
                continue

            contents.append(extract_email_content(message))

        created_count = 0
        duplicate_count = 0

        try:
            with self._session_factory() as session:
                repository = GmailEmailRepository(
                    session,
                    self._email_cipher,
                )

                for content in contents:
                    result = repository.save(
                        user_id=user_id,
                        account_id=account_id,
                        content=content,
                    )

                    if result is None:
                        raise GmailSyncError("Connected Gmail account is no longer available")

                    if result.created:
                        created_count += 1
                    else:
                        duplicate_count += 1

                session.commit()

        except (SQLAlchemyError, GmailContentEncryptionError):
            raise GmailSyncError("Unable to persist synchronized Gmail emails") from None

        return GmailSyncResult(
            listed_count=len(page.messages),
            created_count=created_count,
            duplicate_count=duplicate_count,
            unavailable_count=unavailable_count,
            next_page_token=page.next_page_token,
        )
