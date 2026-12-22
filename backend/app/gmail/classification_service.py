from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID

from sqlalchemy.orm import Session

from app.gmail.classification import (
    CLASSIFICATION_PROMPT_VERSION,
    CLASSIFICATION_SYSTEM_PROMPT,
    EmailClassificationError,
    EmailClassifier,
)
from app.gmail.encryption import (
    GmailContentCipher,
    GmailContentEncryptionError,
)
from app.repositories.gmail_email import GmailEmailRepository
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationData,
    GmailEmailClassificationRepository,
)

DEFAULT_CLASSIFICATION_BATCH_SIZE = 10
MAX_CLASSIFICATION_BATCH_SIZE = 25


class GmailClassificationServiceError(RuntimeError):
    pass


class GmailClassificationEmailNotFoundError(GmailClassificationServiceError):
    pass


class GmailClassificationAccountNotFoundError(GmailClassificationServiceError):
    pass


@dataclass(frozen=True, slots=True)
class GmailClassificationResult:
    classification: GmailEmailClassificationData
    created: bool


@dataclass(frozen=True, slots=True)
class GmailClassificationBatchResult:
    selected_count: int
    created_count: int
    existing_count: int
    failed_count: int
    unavailable_count: int


class GmailClassificationService:
    def __init__(
        self,
        *,
        session_factory: Callable[[], Session],
        email_cipher: GmailContentCipher,
        classifier: EmailClassifier,
        model_name: str,
    ) -> None:
        self._session_factory = session_factory
        self._email_cipher = email_cipher
        self._classifier = classifier
        self._model_name = model_name

        self._prompt_sha256 = sha256(CLASSIFICATION_SYSTEM_PROMPT.encode("utf-8")).hexdigest()

    def classify_email(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        message_id: str,
    ) -> GmailClassificationResult:
        with self._session_factory() as session:
            emails = GmailEmailRepository(
                session,
                self._email_cipher,
            )

            email = emails.get_by_message_id(
                user_id=user_id,
                account_id=account_id,
                message_id=message_id,
            )

            if email is None:
                raise GmailClassificationEmailNotFoundError("Stored Gmail email is unavailable")

            classifications = GmailEmailClassificationRepository(session)

            existing = classifications.get_by_email_id(
                user_id=user_id,
                account_id=account_id,
                email_id=email.id,
            )

            if existing is not None:
                return GmailClassificationResult(
                    classification=existing,
                    created=False,
                )

        prediction = self._classifier.classify(email.content)

        with self._session_factory() as session:
            classifications = GmailEmailClassificationRepository(session)

            saved = classifications.save_prediction(
                user_id=user_id,
                account_id=account_id,
                email_id=email.id,
                predicted_category=prediction.category,
                model_name=self._model_name,
                prompt_version=CLASSIFICATION_PROMPT_VERSION,
                prompt_sha256=self._prompt_sha256,
            )

            if saved is None:
                raise GmailClassificationEmailNotFoundError("Stored Gmail email is unavailable")

            classification = classifications.get_by_email_id(
                user_id=user_id,
                account_id=account_id,
                email_id=email.id,
            )

            if classification is None:
                raise GmailClassificationServiceError("Unable to retrieve saved classification")

            session.commit()

            return GmailClassificationResult(
                classification=classification,
                created=saved.created,
            )

    def classify_batch(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        limit: int = DEFAULT_CLASSIFICATION_BATCH_SIZE,
    ) -> GmailClassificationBatchResult:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_CLASSIFICATION_BATCH_SIZE
        ):
            raise ValueError(
                "Classification batch limit must be an integer "
                f"between 1 and {MAX_CLASSIFICATION_BATCH_SIZE}"
            )

        with self._session_factory() as session:
            repository = GmailEmailClassificationRepository(session)

            message_ids = repository.list_unclassified_message_ids(
                user_id=user_id,
                account_id=account_id,
                limit=limit,
            )

            if message_ids is None:
                raise GmailClassificationAccountNotFoundError(
                    "Connected Gmail account is unavailable"
                )

        created_count = 0
        existing_count = 0
        failed_count = 0
        unavailable_count = 0

        for message_id in message_ids:
            try:
                result = self.classify_email(
                    user_id=user_id,
                    account_id=account_id,
                    message_id=message_id,
                )

            except GmailClassificationEmailNotFoundError:
                unavailable_count += 1

            except (
                EmailClassificationError,
                GmailContentEncryptionError,
            ):
                failed_count += 1

            else:
                if result.created:
                    created_count += 1
                else:
                    existing_count += 1

        return GmailClassificationBatchResult(
            selected_count=len(message_ids),
            created_count=created_count,
            existing_count=existing_count,
            failed_count=failed_count,
            unavailable_count=unavailable_count,
        )
