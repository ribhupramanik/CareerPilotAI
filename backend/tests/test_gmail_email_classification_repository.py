from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.gmail.classification import EmailCategory
from app.models.gmail_email import GmailEmail
from app.models.gmail_email_classification import GmailEmailClassification
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationRepository,
)
from app.repositories.user import UserRepository

MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
PROMPT_VERSION = "2"
PROMPT_SHA256 = "a" * 64


@pytest.fixture
def classification_context(gmail_email_classification_session):
    session = gmail_email_classification_session

    users = UserRepository(session)
    accounts = ConnectedAccountRepository(session)

    owner = users.create(
        email="classification-owner@example.com",
        display_name="Owner",
    )

    outsider = users.create(
        email="classification-outsider@example.com",
        display_name="Outsider",
    )

    account = accounts.create(
        user_id=owner.id,
        provider="google",
        provider_subject="classification-owner-primary",
        email="classification-primary@example.com",
    )

    second_account = accounts.create(
        user_id=owner.id,
        provider="google",
        provider_subject="classification-owner-secondary",
        email="classification-secondary@example.com",
    )

    outsider_account = accounts.create(
        user_id=outsider.id,
        provider="google",
        provider_subject="classification-outsider",
        email="classification-outsider@example.com",
    )

    email = GmailEmail(
        id=uuid4(),
        connected_account_id=account.id,
        gmail_message_id="classification-message-1",
        gmail_thread_id="classification-thread-1",
        received_at=datetime(2026, 12, 21, 10, 30, tzinfo=UTC),
        encrypted_content="test-encrypted-content",
    )

    another_email = GmailEmail(
        id=uuid4(),
        connected_account_id=account.id,
        gmail_message_id="classification-message-2",
        gmail_thread_id="classification-thread-2",
        received_at=datetime(2026, 12, 21, 11, 30, tzinfo=UTC),
        encrypted_content="another-test-encrypted-content",
    )

    session.add_all([email, another_email])
    session.flush()

    return SimpleNamespace(
        session=session,
        repository=GmailEmailClassificationRepository(session),
        owner=owner,
        outsider=outsider,
        account=account,
        second_account=second_account,
        outsider_account=outsider_account,
        email=email,
        another_email=another_email,
    )


def save_prediction(
    context,
    *,
    category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    model_name=MODEL_NAME,
    prompt_version=PROMPT_VERSION,
    prompt_sha256=PROMPT_SHA256,
    **overrides,
):
    arguments = {
        "user_id": context.owner.id,
        "account_id": context.account.id,
        "email_id": context.email.id,
        "predicted_category": category,
        "model_name": model_name,
        "prompt_version": prompt_version,
        "prompt_sha256": prompt_sha256,
    }

    arguments.update(overrides)

    return context.repository.save_prediction(**arguments)


def get_classification(context, **overrides):
    arguments = {
        "user_id": context.owner.id,
        "account_id": context.account.id,
        "email_id": context.email.id,
    }

    arguments.update(overrides)

    return context.repository.get_by_email_id(**arguments)


@pytest.mark.parametrize("category", list(EmailCategory))
def test_repository_saves_prediction_with_pending_review(
    classification_context,
    category,
):
    context = classification_context

    result = save_prediction(context, category=category)

    assert result is not None
    assert result.gmail_email_id == context.email.id
    assert result.created is True

    stored = context.session.get(
        GmailEmailClassification,
        context.email.id,
    )

    assert stored is not None
    assert stored.predicted_category == category.value
    assert stored.model_name == MODEL_NAME
    assert stored.prompt_version == PROMPT_VERSION
    assert stored.prompt_sha256 == PROMPT_SHA256
    assert stored.review_status == "pending"
    assert stored.classified_at is not None
    assert stored.classified_at.utcoffset() is not None
    assert stored.reviewed_category is None
    assert stored.reviewed_at is None


def test_repository_returns_owned_classification(
    classification_context,
):
    context = classification_context

    save_prediction(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    classification = get_classification(context)

    assert classification is not None
    assert classification.gmail_email_id == context.email.id

    assert classification.predicted_category is EmailCategory.INTERVIEW_INVITATION

    assert classification.model_name == MODEL_NAME
    assert classification.prompt_version == PROMPT_VERSION
    assert classification.prompt_sha256 == PROMPT_SHA256
    assert classification.review_status == "pending"
    assert classification.classified_at is not None
    assert classification.reviewed_category is None
    assert classification.reviewed_at is None


def test_repository_returns_none_for_unclassified_email(
    classification_context,
):
    assert get_classification(classification_context) is None


def test_repository_preserves_existing_prediction(
    classification_context,
):
    context = classification_context

    save_prediction(
        context,
        category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    )

    original = get_classification(context)

    result = save_prediction(
        context,
        category=EmailCategory.REJECTION,
        model_name="different-model",
        prompt_version="3",
        prompt_sha256="b" * 64,
    )

    assert result is not None
    assert result.gmail_email_id == context.email.id
    assert result.created is False

    current = get_classification(context)

    assert current == original

    assert current.predicted_category is EmailCategory.APPLICATION_ACKNOWLEDGEMENT

    assert current.model_name == MODEL_NAME
    assert current.prompt_version == PROMPT_VERSION
    assert current.prompt_sha256 == PROMPT_SHA256


def test_repository_preserves_existing_user_review(
    classification_context,
):
    context = classification_context

    save_prediction(context)

    stored = context.session.get(
        GmailEmailClassification,
        context.email.id,
    )

    reviewed_at = datetime.now(UTC)

    stored.review_status = "reviewed"
    stored.reviewed_category = EmailCategory.APPLICATION_UPDATE.value
    stored.reviewed_at = reviewed_at

    context.session.flush()

    original = get_classification(context)

    result = save_prediction(
        context,
        category=EmailCategory.REJECTION,
        model_name="different-model",
    )

    assert result is not None
    assert result.created is False

    current = get_classification(context)

    assert current == original
    assert current.review_status == "reviewed"
    assert current.reviewed_category is EmailCategory.APPLICATION_UPDATE
    assert current.reviewed_at == reviewed_at


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "wrong_owned_account",
        "foreign_account",
        "missing_account",
        "missing_email",
    ],
)
def test_repository_rejects_unauthorized_prediction(
    classification_context,
    scenario,
):
    context = classification_context

    overrides = {
        "wrong_user": {
            "user_id": context.outsider.id,
        },
        "wrong_owned_account": {
            "account_id": context.second_account.id,
        },
        "foreign_account": {
            "user_id": context.outsider.id,
            "account_id": context.outsider_account.id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
        "missing_email": {
            "email_id": uuid4(),
        },
    }

    result = save_prediction(
        context,
        **overrides[scenario],
    )

    assert result is None

    assert (
        context.session.get(
            GmailEmailClassification,
            context.email.id,
        )
        is None
    )


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "wrong_owned_account",
        "foreign_account",
        "missing_account",
        "missing_email",
    ],
)
def test_repository_does_not_disclose_unauthorized_classification(
    classification_context,
    scenario,
):
    context = classification_context

    save_prediction(context)

    overrides = {
        "wrong_user": {
            "user_id": context.outsider.id,
        },
        "wrong_owned_account": {
            "account_id": context.second_account.id,
        },
        "foreign_account": {
            "user_id": context.outsider.id,
            "account_id": context.outsider_account.id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
        "missing_email": {
            "email_id": uuid4(),
        },
    }

    result = get_classification(
        context,
        **overrides[scenario],
    )

    assert result is None


def test_repository_stores_independent_email_classifications(
    classification_context,
):
    context = classification_context

    first_result = save_prediction(
        context,
        category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    )

    second_result = save_prediction(
        context,
        email_id=context.another_email.id,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    assert first_result is not None
    assert second_result is not None
    assert first_result.created is True
    assert second_result.created is True

    first = get_classification(context)

    second = get_classification(
        context,
        email_id=context.another_email.id,
    )

    assert first is not None
    assert second is not None

    assert first.predicted_category is EmailCategory.APPLICATION_ACKNOWLEDGEMENT

    assert second.predicted_category is EmailCategory.INTERVIEW_INVITATION


def test_repository_does_not_commit_transactions(
    classification_context,
    monkeypatch,
):
    context = classification_context

    def unexpected_commit():
        pytest.fail("Repository must not commit transactions")

    monkeypatch.setattr(
        context.session,
        "commit",
        unexpected_commit,
    )

    result = save_prediction(context)

    assert result is not None
    assert result.created is True
    assert get_classification(context) is not None


def review_classification(
    context,
    *,
    category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    **overrides,
):
    arguments = {
        "user_id": context.owner.id,
        "account_id": context.account.id,
        "email_id": context.email.id,
        "reviewed_category": category,
    }

    arguments.update(overrides)

    return context.repository.review(**arguments)


@pytest.mark.parametrize("category", list(EmailCategory))
def test_repository_reviews_classification(
    classification_context,
    category,
):
    context = classification_context

    save_prediction(
        context,
        category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    )

    original = get_classification(context)
    started_at = datetime.now(UTC)

    reviewed = review_classification(
        context,
        category=category,
    )

    completed_at = datetime.now(UTC)

    assert reviewed is not None
    assert reviewed.gmail_email_id == context.email.id
    assert reviewed.review_status == "reviewed"
    assert reviewed.reviewed_category is category
    assert reviewed.reviewed_at is not None
    assert reviewed.reviewed_at.utcoffset() is not None
    assert started_at <= reviewed.reviewed_at <= completed_at

    assert reviewed.predicted_category is original.predicted_category

    assert reviewed.model_name == original.model_name
    assert reviewed.prompt_version == original.prompt_version
    assert reviewed.prompt_sha256 == original.prompt_sha256
    assert reviewed.classified_at == original.classified_at

    persisted = get_classification(context)

    assert persisted == reviewed


def test_repository_identical_review_is_idempotent(
    classification_context,
):
    context = classification_context

    save_prediction(context)

    first = review_classification(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    second = review_classification(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    assert first is not None
    assert second is not None
    assert first.reviewed_at is not None
    assert second == first


def test_repository_allows_user_to_correct_existing_review(
    classification_context,
):
    context = classification_context

    save_prediction(
        context,
        category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    )

    old_timestamp = datetime(2026, 1, 1, 10, 30, tzinfo=UTC)

    stored = context.session.get(
        GmailEmailClassification,
        context.email.id,
    )

    stored.classified_at = old_timestamp
    stored.review_status = "reviewed"
    stored.reviewed_category = EmailCategory.INTERVIEW_INVITATION.value
    stored.reviewed_at = old_timestamp

    context.session.flush()

    original = get_classification(context)
    started_at = datetime.now(UTC)

    corrected = review_classification(
        context,
        category=EmailCategory.APPLICATION_UPDATE,
    )

    completed_at = datetime.now(UTC)

    assert corrected is not None
    assert corrected.review_status == "reviewed"

    assert corrected.reviewed_category is EmailCategory.APPLICATION_UPDATE

    assert corrected.reviewed_at is not None
    assert corrected.reviewed_at > old_timestamp
    assert started_at <= corrected.reviewed_at <= completed_at

    assert corrected.predicted_category is original.predicted_category

    assert corrected.model_name == original.model_name
    assert corrected.prompt_version == original.prompt_version
    assert corrected.prompt_sha256 == original.prompt_sha256
    assert corrected.classified_at == original.classified_at

    assert get_classification(context) == corrected


def test_repository_cannot_review_unclassified_email(
    classification_context,
):
    context = classification_context

    result = review_classification(context)

    assert result is None
    assert get_classification(context) is None


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong_user",
        "wrong_owned_account",
        "foreign_account",
        "missing_account",
        "missing_email",
    ],
)
def test_repository_rejects_unauthorized_review(
    classification_context,
    scenario,
):
    context = classification_context

    save_prediction(context)

    original = get_classification(context)

    overrides = {
        "wrong_user": {
            "user_id": context.outsider.id,
        },
        "wrong_owned_account": {
            "account_id": context.second_account.id,
        },
        "foreign_account": {
            "user_id": context.outsider.id,
            "account_id": context.outsider_account.id,
        },
        "missing_account": {
            "account_id": uuid4(),
        },
        "missing_email": {
            "email_id": uuid4(),
        },
    }

    result = review_classification(
        context,
        category=EmailCategory.REJECTION,
        **overrides[scenario],
    )

    assert result is None
    assert get_classification(context) == original


def test_repository_review_does_not_modify_other_classifications(
    classification_context,
):
    context = classification_context

    save_prediction(
        context,
        category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
    )

    save_prediction(
        context,
        email_id=context.another_email.id,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    original_other = get_classification(
        context,
        email_id=context.another_email.id,
    )

    reviewed = review_classification(
        context,
        category=EmailCategory.APPLICATION_UPDATE,
    )

    assert reviewed is not None
    assert reviewed.review_status == "reviewed"

    current_other = get_classification(
        context,
        email_id=context.another_email.id,
    )

    assert current_other == original_other
    assert current_other.review_status == "pending"
    assert current_other.reviewed_category is None
    assert current_other.reviewed_at is None


def test_repository_review_does_not_commit_transactions(
    classification_context,
    monkeypatch,
):
    context = classification_context

    save_prediction(context)

    def unexpected_commit():
        pytest.fail("Repository must not commit transactions")

    monkeypatch.setattr(
        context.session,
        "commit",
        unexpected_commit,
    )

    result = review_classification(
        context,
        category=EmailCategory.INTERVIEW_INVITATION,
    )

    assert result is not None
    assert result.review_status == "reviewed"
    assert get_classification(context) == result
