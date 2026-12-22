from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from app.gmail.classification import (
    CLASSIFICATION_PROMPT_VERSION,
    CLASSIFICATION_SYSTEM_PROMPT,
    EmailCategory,
    EmailClassification,
    EmailClassificationError,
    EmailClassifier,
)
from app.gmail.classification_service import (
    GmailClassificationEmailNotFoundError,
    GmailClassificationService,
    GmailClassificationServiceError,
)
from app.gmail.content import GmailEmailContent
from app.gmail.encryption import (
    GmailContentEncryptionError,
    create_gmail_content_cipher,
)
from app.models.gmail_email import GmailEmail
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email import GmailEmailRepository
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationRepository,
)
from app.repositories.user import UserRepository

MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"


@pytest.fixture
def classification_service_context(
    gmail_email_classification_connection,
):
    session_factory = sessionmaker(
        bind=gmail_email_classification_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    cipher = create_gmail_content_cipher(SecretStr(Fernet.generate_key().decode("ascii")))

    content = GmailEmailContent(
        message_id="service-message-1",
        thread_id="service-thread-1",
        received_at=datetime(2026, 12, 21, 10, 30, tzinfo=UTC),
        label_ids=("INBOX",),
        subject="Thank you for your application",
        sender="Recruitment Team <careers@example.com>",
        body_text=("We have received your application for the Python Developer position."),
        snippet="We have received your application.",
        body_truncated=False,
    )

    classifier = Mock(spec=EmailClassifier)

    classifier.classify.return_value = EmailClassification(
        category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    )

    with session_factory() as session:
        users = UserRepository(session)
        accounts = ConnectedAccountRepository(session)

        owner = users.create(
            email="service-owner@example.com",
            display_name="Service Owner",
        )

        outsider = users.create(
            email="service-outsider@example.com",
            display_name="Service Outsider",
        )

        account = accounts.create(
            user_id=owner.id,
            provider="google",
            provider_subject="classification-service-primary",
            email="service-primary@example.com",
        )

        second_account = accounts.create(
            user_id=owner.id,
            provider="google",
            provider_subject="classification-service-secondary",
            email="service-secondary@example.com",
        )

        outsider_account = accounts.create(
            user_id=outsider.id,
            provider="google",
            provider_subject="classification-service-outsider",
            email="service-outsider@example.com",
        )

        saved = GmailEmailRepository(
            session,
            cipher,
        ).save(
            user_id=owner.id,
            account_id=account.id,
            content=content,
        )

        assert saved is not None

        context = SimpleNamespace(
            session_factory=session_factory,
            cipher=cipher,
            content=content,
            classifier=classifier,
            user_id=owner.id,
            account_id=account.id,
            email_id=saved.id,
            second_account_id=second_account.id,
            outsider_id=outsider.id,
            outsider_account_id=outsider_account.id,
        )

        session.commit()

    return context


def create_service(context, **overrides):
    arguments = {
        "session_factory": context.session_factory,
        "email_cipher": context.cipher,
        "classifier": context.classifier,
        "model_name": MODEL_NAME,
    }

    arguments.update(overrides)

    return GmailClassificationService(**arguments)


def classify_email(context, *, service=None, **overrides):
    if service is None:
        service = create_service(context)

    arguments = {
        "user_id": context.user_id,
        "account_id": context.account_id,
        "message_id": context.content.message_id,
    }

    arguments.update(overrides)

    return service.classify_email(**arguments)


def get_classification(context):
    with context.session_factory() as session:
        return GmailEmailClassificationRepository(session).get_by_email_id(
            user_id=context.user_id,
            account_id=context.account_id,
            email_id=context.email_id,
        )


def test_service_classifies_and_persists_owned_email(
    classification_service_context,
):
    context = classification_service_context

    result = classify_email(context)

    assert result.created is True

    classification = result.classification

    assert classification.gmail_email_id == context.email_id

    assert classification.predicted_category is EmailCategory.APPLICATION_ACKNOWLEDGEMENT

    assert classification.model_name == MODEL_NAME

    assert classification.prompt_version == CLASSIFICATION_PROMPT_VERSION

    assert (
        classification.prompt_sha256
        == sha256(CLASSIFICATION_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    )

    assert classification.review_status == "pending"
    assert classification.reviewed_category is None
    assert classification.reviewed_at is None

    context.classifier.classify.assert_called_once_with(context.content)

    assert get_classification(context) == classification


@pytest.mark.parametrize("already_reviewed", [True, False])
def test_service_reuses_existing_classification(
    classification_service_context,
    already_reviewed,
):
    context = classification_service_context

    first = classify_email(context)

    if already_reviewed:
        with context.session_factory() as session:
            reviewed = GmailEmailClassificationRepository(session).review(
                user_id=context.user_id,
                account_id=context.account_id,
                email_id=context.email_id,
                reviewed_category=EmailCategory.APPLICATION_UPDATE,
            )

            assert reviewed is not None

            session.commit()

    original = get_classification(context)

    second = classify_email(context)

    assert first.created is True
    assert second.created is False
    assert second.classification == original
    assert context.classifier.classify.call_count == 1


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "wrong_owned_account",
        "foreign_account",
        "missing_message",
        "missing_account",
    ],
)
def test_service_rejects_unavailable_email(
    classification_service_context,
    scenario,
):
    context = classification_service_context

    overrides = {
        "wrong_user": {
            "user_id": context.outsider_id,
        },
        "wrong_owned_account": {
            "account_id": context.second_account_id,
        },
        "foreign_account": {
            "user_id": context.outsider_id,
            "account_id": context.outsider_account_id,
        },
        "missing_message": {
            "message_id": "nonexistent-message",
        },
        "missing_account": {
            "account_id": uuid4(),
        },
    }

    with pytest.raises(GmailClassificationEmailNotFoundError):
        classify_email(
            context,
            **overrides[scenario],
        )

    context.classifier.classify.assert_not_called()

    assert get_classification(context) is None


def test_service_leaves_failed_classification_retryable(
    classification_service_context,
):
    context = classification_service_context

    context.classifier.classify.side_effect = EmailClassificationError("Classification failed")

    with pytest.raises(EmailClassificationError):
        classify_email(context)

    assert get_classification(context) is None

    context.classifier.classify.side_effect = None

    result = classify_email(context)

    assert result.created is True
    assert result.classification.review_status == "pending"
    assert context.classifier.classify.call_count == 2


def test_service_preserves_prediction_created_during_inference(
    classification_service_context,
):
    context = classification_service_context

    def classify_with_concurrent_prediction(content):
        with context.session_factory() as session:
            repository = GmailEmailClassificationRepository(session)

            saved = repository.save_prediction(
                user_id=context.user_id,
                account_id=context.account_id,
                email_id=context.email_id,
                predicted_category=EmailCategory.INTERVIEW_INVITATION,
                model_name="existing-model",
                prompt_version="1",
                prompt_sha256="b" * 64,
            )

            assert saved is not None
            assert saved.created is True

            reviewed = repository.review(
                user_id=context.user_id,
                account_id=context.account_id,
                email_id=context.email_id,
                reviewed_category=EmailCategory.APPLICATION_UPDATE,
            )

            assert reviewed is not None

            session.commit()

        return EmailClassification(
            category=EmailCategory.REJECTION,
        )

    context.classifier.classify.side_effect = classify_with_concurrent_prediction

    result = classify_email(context)

    assert result.created is False

    assert result.classification.predicted_category is EmailCategory.INTERVIEW_INVITATION

    assert result.classification.reviewed_category is EmailCategory.APPLICATION_UPDATE

    assert result.classification.model_name == "existing-model"
    assert result.classification.prompt_version == "1"
    assert result.classification.prompt_sha256 == "b" * 64
    assert result.classification.review_status == "reviewed"

    assert get_classification(context) == result.classification


def test_service_handles_email_deleted_during_inference(
    classification_service_context,
):
    context = classification_service_context

    def classify_after_email_deletion(content):
        with context.session_factory() as session:
            email = session.get(
                GmailEmail,
                context.email_id,
            )

            assert email is not None

            session.delete(email)
            session.commit()

        return EmailClassification(
            category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
        )

    context.classifier.classify.side_effect = classify_after_email_deletion

    with pytest.raises(GmailClassificationEmailNotFoundError):
        classify_email(context)

    assert get_classification(context) is None


def test_service_does_not_hold_database_transaction_during_inference(
    classification_service_context,
):
    context = classification_service_context

    opened_sessions = []

    def tracked_session_factory():
        session = context.session_factory()
        opened_sessions.append(session)

        return session

    def classify_without_open_transaction(content):
        assert len(opened_sessions) == 1
        assert not opened_sessions[0].in_transaction()

        return EmailClassification(
            category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
        )

    context.classifier.classify.side_effect = classify_without_open_transaction

    service = create_service(
        context,
        session_factory=tracked_session_factory,
    )

    result = classify_email(
        context,
        service=service,
    )

    assert result.created is True

    assert all(not session.in_transaction() for session in opened_sessions)


def test_service_does_not_classify_corrupted_encrypted_email(
    classification_service_context,
):
    context = classification_service_context

    with context.session_factory() as session:
        email = session.get(
            GmailEmail,
            context.email_id,
        )

        assert email is not None

        email.encrypted_content = "invalid-ciphertext"

        session.commit()

    with pytest.raises(GmailContentEncryptionError):
        classify_email(context)

    context.classifier.classify.assert_not_called()

    assert get_classification(context) is None


def test_service_rolls_back_failed_classification_commit(
    classification_service_context,
    monkeypatch,
):
    context = classification_service_context

    opened_sessions = []

    def failing_session_factory():
        session = context.session_factory()
        opened_sessions.append(session)

        if len(opened_sessions) == 2:
            failing_commit = Mock(side_effect=SQLAlchemyError("Commit failed"))

            monkeypatch.setattr(
                session,
                "commit",
                failing_commit,
            )

        return session

    service = create_service(
        context,
        session_factory=failing_session_factory,
    )

    with pytest.raises(SQLAlchemyError):
        classify_email(
            context,
            service=service,
        )

    assert get_classification(context) is None


def test_service_rolls_back_when_saved_classification_is_unavailable(
    classification_service_context,
    monkeypatch,
):
    context = classification_service_context

    with monkeypatch.context() as patch:
        patch.setattr(
            GmailEmailClassificationRepository,
            "get_by_email_id",
            Mock(return_value=None),
        )

        with pytest.raises(
            GmailClassificationServiceError,
            match="Unable to retrieve saved classification",
        ):
            classify_email(context)

    context.classifier.classify.assert_called_once_with(context.content)

    assert get_classification(context) is None
