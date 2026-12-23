from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import and_, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from app.gmail.content import GmailEmailContent
from app.gmail.encryption import (
    GmailContentCipher,
    GmailContentEncryptionError,
)
from app.models.connected_account import ConnectedAccount
from app.models.gmail_email import GmailEmail
from app.models.gmail_email_classification import GmailEmailClassification
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationData,
    to_classification_data,
)


@dataclass(frozen=True, slots=True)
class GmailEmailSaveResult:
    id: UUID
    created: bool


@dataclass(frozen=True, slots=True)
class GmailEmailData:
    id: UUID
    content: GmailEmailContent = field(repr=False)


GmailEmailReviewFilter = Literal[
    "all",
    "unclassified",
    "pending",
    "reviewed",
]


@dataclass(frozen=True, slots=True)
class GmailEmailCursor:
    received_at: datetime
    email_id: UUID


@dataclass(frozen=True, slots=True)
class GmailEmailListItemData:
    email: GmailEmailData
    classification: GmailEmailClassificationData | None


@dataclass(frozen=True, slots=True)
class GmailEmailPageData:
    items: tuple[GmailEmailListItemData, ...]
    next_cursor: GmailEmailCursor | None


class GmailEmailRepository:
    def __init__(
        self,
        session: Session,
        cipher: GmailContentCipher,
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

        return self._session.scalar(statement) is not None

    def save(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        content: GmailEmailContent,
    ) -> GmailEmailSaveResult | None:
        if not self._lock_owned_account(
            user_id=user_id,
            account_id=account_id,
        ):
            return None

        ciphertext = self._cipher.encrypt(
            user_id=user_id,
            account_id=account_id,
            content=content,
        )

        statement = (
            insert(GmailEmail)
            .values(
                id=uuid4(),
                connected_account_id=account_id,
                gmail_message_id=content.message_id,
                gmail_thread_id=content.thread_id,
                received_at=content.received_at,
                encrypted_content=ciphertext,
            )
            .on_conflict_do_nothing(constraint="uq_gmail_emails_account_message")
            .returning(GmailEmail.id)
        )

        created_id = self._session.execute(statement).scalar_one_or_none()

        if created_id is not None:
            return GmailEmailSaveResult(
                id=created_id,
                created=True,
            )

        existing_id = self._session.execute(
            select(GmailEmail.id).where(
                GmailEmail.connected_account_id == account_id,
                GmailEmail.gmail_message_id == content.message_id,
            )
        ).scalar_one()

        return GmailEmailSaveResult(
            id=existing_id,
            created=False,
        )

    def _decrypt_email(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        email: GmailEmail,
    ) -> GmailEmailData:
        content = self._cipher.decrypt(
            user_id=user_id,
            account_id=account_id,
            message_id=email.gmail_message_id,
            ciphertext=email.encrypted_content,
        )

        if content.thread_id != email.gmail_thread_id or content.received_at != email.received_at:
            raise GmailContentEncryptionError(
                "Stored Gmail email metadata does not match encrypted content"
            )

        return GmailEmailData(
            id=email.id,
            content=content,
        )

    def _get_owned_email(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        email_filter: ColumnElement[bool],
    ) -> GmailEmailData | None:
        statement = (
            select(GmailEmail)
            .join(
                ConnectedAccount,
                GmailEmail.connected_account_id == ConnectedAccount.id,
            )
            .where(
                ConnectedAccount.user_id == user_id,
                ConnectedAccount.id == account_id,
                email_filter,
            )
        )

        email = self._session.execute(statement).scalar_one_or_none()

        if email is None:
            return None

        return self._decrypt_email(
            user_id=user_id,
            account_id=account_id,
            email=email,
        )

    def get_by_message_id(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        message_id: str,
    ) -> GmailEmailData | None:
        return self._get_owned_email(
            user_id=user_id,
            account_id=account_id,
            email_filter=GmailEmail.gmail_message_id == message_id,
        )

    def get_by_id(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        email_id: UUID,
    ) -> GmailEmailData | None:
        return self._get_owned_email(
            user_id=user_id,
            account_id=account_id,
            email_filter=GmailEmail.id == email_id,
        )

    def list_page(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        limit: int,
        review_status: GmailEmailReviewFilter = "all",
        before: GmailEmailCursor | None = None,
    ) -> GmailEmailPageData | None:
        owned_account_id = self._session.execute(
            select(ConnectedAccount.id).where(
                ConnectedAccount.id == account_id,
                ConnectedAccount.user_id == user_id,
            )
        ).scalar_one_or_none()

        if owned_account_id is None:
            return None

        statement = (
            select(
                GmailEmail,
                GmailEmailClassification,
            )
            .join(
                ConnectedAccount,
                GmailEmail.connected_account_id == ConnectedAccount.id,
            )
            .outerjoin(
                GmailEmailClassification,
                GmailEmailClassification.gmail_email_id == GmailEmail.id,
            )
            .where(
                GmailEmail.connected_account_id == account_id,
                ConnectedAccount.user_id == user_id,
            )
        )

        if review_status == "unclassified":
            statement = statement.where(GmailEmailClassification.gmail_email_id.is_(None))

        elif review_status != "all":
            statement = statement.where(GmailEmailClassification.review_status == review_status)

        if before is not None:
            statement = statement.where(
                or_(
                    GmailEmail.received_at < before.received_at,
                    and_(
                        GmailEmail.received_at == before.received_at,
                        GmailEmail.id < before.email_id,
                    ),
                )
            )

        statement = statement.order_by(
            GmailEmail.received_at.desc(),
            GmailEmail.id.desc(),
        ).limit(limit + 1)

        records = self._session.execute(statement).all()

        items = tuple(
            GmailEmailListItemData(
                email=self._decrypt_email(
                    user_id=user_id,
                    account_id=account_id,
                    email=email,
                ),
                classification=(
                    to_classification_data(classification) if classification is not None else None
                ),
            )
            for email, classification in records[:limit]
        )

        next_cursor = None

        if len(records) > limit:
            last_email = records[limit - 1][0]

            next_cursor = GmailEmailCursor(
                received_at=last_email.received_at,
                email_id=last_email.id,
            )

        return GmailEmailPageData(
            items=items,
            next_cursor=next_cursor,
        )
