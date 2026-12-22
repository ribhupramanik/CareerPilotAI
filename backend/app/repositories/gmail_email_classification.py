from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.gmail.classification import EmailCategory
from app.models.connected_account import ConnectedAccount
from app.models.gmail_email import GmailEmail
from app.models.gmail_email_classification import GmailEmailClassification


@dataclass(frozen=True, slots=True)
class GmailEmailClassificationSaveResult:
    gmail_email_id: UUID
    created: bool


@dataclass(frozen=True, slots=True)
class GmailEmailClassificationData:
    gmail_email_id: UUID
    predicted_category: EmailCategory
    model_name: str
    prompt_version: str
    prompt_sha256: str
    review_status: str
    classified_at: datetime
    reviewed_category: EmailCategory | None
    reviewed_at: datetime | None


class GmailEmailClassificationRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save_prediction(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        email_id: UUID,
        predicted_category: EmailCategory,
        model_name: str,
        prompt_version: str,
        prompt_sha256: str,
    ) -> GmailEmailClassificationSaveResult | None:
        owned_account_id = self._session.execute(
            select(ConnectedAccount.id)
            .where(
                ConnectedAccount.id == account_id,
                ConnectedAccount.user_id == user_id,
            )
            .with_for_update()
        ).scalar_one_or_none()

        if owned_account_id is None:
            return None

        owned_email_id = self._session.execute(
            select(GmailEmail.id)
            .where(
                GmailEmail.id == email_id,
                GmailEmail.connected_account_id == account_id,
            )
            .with_for_update()
        ).scalar_one_or_none()

        if owned_email_id is None:
            return None

        statement = (
            insert(GmailEmailClassification)
            .values(
                gmail_email_id=email_id,
                predicted_category=predicted_category.value,
                model_name=model_name,
                prompt_version=prompt_version,
                prompt_sha256=prompt_sha256,
                review_status="pending",
            )
            .on_conflict_do_nothing(
                index_elements=[GmailEmailClassification.gmail_email_id],
            )
            .returning(
                GmailEmailClassification.gmail_email_id,
            )
        )

        created_id = self._session.execute(statement).scalar_one_or_none()

        return GmailEmailClassificationSaveResult(
            gmail_email_id=email_id,
            created=created_id is not None,
        )

    def get_by_email_id(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        email_id: UUID,
    ) -> GmailEmailClassificationData | None:
        statement = (
            select(GmailEmailClassification)
            .join(
                GmailEmail,
                GmailEmail.id == GmailEmailClassification.gmail_email_id,
            )
            .join(
                ConnectedAccount,
                ConnectedAccount.id == GmailEmail.connected_account_id,
            )
            .where(
                GmailEmailClassification.gmail_email_id == email_id,
                GmailEmail.connected_account_id == account_id,
                ConnectedAccount.user_id == user_id,
            )
            .execution_options(populate_existing=True)
        )

        classification = self._session.execute(statement).scalar_one_or_none()

        if classification is None:
            return None

        return GmailEmailClassificationData(
            gmail_email_id=classification.gmail_email_id,
            predicted_category=EmailCategory(classification.predicted_category),
            model_name=classification.model_name,
            prompt_version=classification.prompt_version,
            prompt_sha256=classification.prompt_sha256,
            review_status=classification.review_status,
            classified_at=classification.classified_at,
            reviewed_category=(
                EmailCategory(classification.reviewed_category)
                if classification.reviewed_category is not None
                else None
            ),
            reviewed_at=classification.reviewed_at,
        )
