from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import delete, func, insert, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from app.db.migrations import create_alembic_config
from app.gmail.classification import EmailCategory
from app.models import (
    ConnectedAccount,
    GmailEmail,
    GmailEmailClassification,
    User,
)
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.user import UserRepository

REVISION = "0009_email_classifications"
PREVIOUS_REVISION = "0008_create_gmail_emails"

REVIEWED_AT = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)


def _create_email(session):
    identifier = uuid4().hex

    user = UserRepository(session).create(email=f"{identifier}@example.com")

    account = ConnectedAccountRepository(session).create(
        user_id=user.id,
        provider="google",
        provider_subject=f"google-{identifier}",
        email=user.email,
    )

    email = GmailEmail(
        connected_account_id=account.id,
        gmail_message_id=f"message-{identifier}",
        gmail_thread_id=f"thread-{identifier}",
        received_at=datetime.now(UTC),
        encrypted_content="synthetic-test-ciphertext",
    )

    session.add(email)
    session.flush()

    return user.id, account.id, email.id


def _classification_values(
    email_id,
    **overrides,
):
    values = {
        "gmail_email_id": email_id,
        "predicted_category": "application_acknowledgement",
        "model_name": "synthetic-local-model",
        "prompt_version": "2",
        "prompt_sha256": "a" * 64,
    }

    values.update(overrides)

    return values


def _create_classification(
    session,
    email_id,
    **overrides,
):
    classification = GmailEmailClassification(
        **_classification_values(
            email_id,
            **overrides,
        )
    )

    session.add(classification)
    session.flush()

    return classification


@pytest.mark.parametrize(
    "category",
    list(EmailCategory),
)
def test_classification_can_be_persisted_with_pending_review(
    gmail_email_classification_session,
    category,
):
    session = gmail_email_classification_session

    _, _, email_id = _create_email(session)

    classification = _create_classification(
        session,
        email_id,
        predicted_category=category.value,
    )

    session.expire_all()

    stored = session.get(
        GmailEmailClassification,
        email_id,
    )

    assert stored is not None
    assert stored.gmail_email_id == classification.gmail_email_id
    assert stored.predicted_category == category.value
    assert stored.model_name == "synthetic-local-model"
    assert stored.prompt_version == "2"
    assert stored.prompt_sha256 == "a" * 64

    assert stored.review_status == "pending"
    assert stored.reviewed_category is None
    assert stored.reviewed_at is None

    assert stored.classified_at.utcoffset() is not None


@pytest.mark.parametrize(
    "reviewed_category",
    [
        "application_acknowledgement",
        "application_update",
    ],
)
def test_classification_can_store_user_review(
    gmail_email_classification_session,
    reviewed_category,
):
    session = gmail_email_classification_session

    _, _, email_id = _create_email(session)

    classification = _create_classification(
        session,
        email_id,
    )

    classification.review_status = "reviewed"
    classification.reviewed_category = reviewed_category
    classification.reviewed_at = datetime.now(UTC)

    session.flush()
    session.expire_all()

    stored = session.get(
        GmailEmailClassification,
        email_id,
    )

    assert stored is not None
    assert stored.review_status == "reviewed"
    assert stored.reviewed_category == reviewed_category
    assert stored.reviewed_at is not None

    assert stored.predicted_category == ("application_acknowledgement")

    assert stored.model_name == "synthetic-local-model"
    assert stored.prompt_version == "2"
    assert stored.prompt_sha256 == "a" * 64


def test_database_rejects_duplicate_classification(
    gmail_email_classification_session,
):
    session = gmail_email_classification_session

    _, _, email_id = _create_email(session)

    _create_classification(session, email_id)

    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.execute(
                insert(GmailEmailClassification).values(**_classification_values(email_id))
            )

    assert error.value.orig.diag.constraint_name == ("pk_gmail_email_classifications")


def test_database_rejects_classification_for_nonexistent_email(
    gmail_email_classification_session,
):
    session = gmail_email_classification_session

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.execute(
                insert(GmailEmailClassification).values(**_classification_values(uuid4()))
            )


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        (
            {"predicted_category": "unsupported"},
            "predicted_category_supported",
        ),
        (
            {"review_status": "approved"},
            "review_status_supported",
        ),
        (
            {
                "review_status": "pending",
                "reviewed_category": "offer",
            },
            "review_state_consistent",
        ),
        (
            {
                "review_status": "pending",
                "reviewed_at": REVIEWED_AT,
            },
            "review_state_consistent",
        ),
        (
            {"review_status": "reviewed"},
            "review_state_consistent",
        ),
        (
            {
                "review_status": "reviewed",
                "reviewed_category": "offer",
            },
            "review_state_consistent",
        ),
        (
            {
                "review_status": "reviewed",
                "reviewed_at": REVIEWED_AT,
            },
            "review_state_consistent",
        ),
        (
            {
                "review_status": "reviewed",
                "reviewed_category": "unsupported",
                "reviewed_at": REVIEWED_AT,
            },
            "reviewed_category_supported",
        ),
        (
            {"model_name": ""},
            "model_name_not_empty",
        ),
        (
            {"model_name": "   "},
            "model_name_not_empty",
        ),
        (
            {"prompt_version": ""},
            "prompt_version_not_empty",
        ),
        (
            {"prompt_version": "   "},
            "prompt_version_not_empty",
        ),
        (
            {"prompt_sha256": "a" * 63},
            "prompt_sha256_format",
        ),
        (
            {"prompt_sha256": "z" * 64},
            "prompt_sha256_format",
        ),
    ],
)
def test_database_rejects_invalid_classification_values(
    gmail_email_classification_session,
    overrides,
    constraint,
):
    session = gmail_email_classification_session

    _, _, email_id = _create_email(session)

    values = _classification_values(
        email_id,
        **overrides,
    )

    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.execute(insert(GmailEmailClassification).values(**values))

    assert error.value.orig.diag.constraint_name == (f"ck_gmail_email_classifications_{constraint}")


@pytest.mark.parametrize(
    "field",
    [
        "gmail_email_id",
        "predicted_category",
        "model_name",
        "prompt_version",
        "prompt_sha256",
        "review_status",
        "classified_at",
    ],
)
def test_database_rejects_missing_required_classification_values(
    gmail_email_classification_session,
    field,
):
    session = gmail_email_classification_session

    _, _, email_id = _create_email(session)

    values = _classification_values(email_id)

    values[field] = None

    with pytest.raises(IntegrityError):
        with session.begin_nested():
            session.execute(insert(GmailEmailClassification).values(**values))


@pytest.mark.parametrize(
    "parent",
    ["email", "account", "user"],
)
def test_deletion_removes_only_related_classifications(
    gmail_email_classification_session,
    parent,
):
    session = gmail_email_classification_session

    user_id, account_id, email_id = _create_email(session)

    _, _, other_email_id = _create_email(session)

    _create_classification(session, email_id)

    _create_classification(
        session,
        other_email_id,
    )

    if parent == "email":
        statement = delete(GmailEmail).where(GmailEmail.id == email_id)

    elif parent == "account":
        statement = delete(ConnectedAccount).where(ConnectedAccount.id == account_id)

    else:
        statement = delete(User).where(User.id == user_id)

    session.execute(statement)

    remaining = session.scalars(select(GmailEmailClassification.gmail_email_id)).all()

    assert remaining == [other_email_id]


def test_database_creates_required_classification_constraints(
    gmail_email_classification_connection,
):
    inspector = inspect(gmail_email_classification_connection)

    table = "gmail_email_classifications"

    primary_key = inspector.get_pk_constraint(table)

    assert primary_key["constrained_columns"] == ["gmail_email_id"]

    foreign_keys = inspector.get_foreign_keys(table)

    assert len(foreign_keys) == 1

    foreign_key = foreign_keys[0]

    assert foreign_key["constrained_columns"] == ["gmail_email_id"]

    assert foreign_key["referred_table"] == "gmail_emails"
    assert foreign_key["referred_columns"] == ["id"]

    assert foreign_key["options"]["ondelete"] == "CASCADE"

    indexes = {index["name"]: index["column_names"] for index in inspector.get_indexes(table)}

    assert indexes["ix_gmail_email_classifications_review_status_classified_at"] == [
        "review_status",
        "classified_at",
    ]


def test_classification_migration_can_be_downgraded_and_upgraded(
    gmail_email_classification_connection,
):
    connection = gmail_email_classification_connection

    with Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        _, _, email_id = _create_email(session)

        _create_classification(
            session,
            email_id,
        )

        session.commit()

    config = create_alembic_config()

    config.attributes["connection"] = connection

    command.downgrade(
        config,
        PREVIOUS_REVISION,
    )

    assert not inspect(connection).has_table("gmail_email_classifications")

    assert inspect(connection).has_table("gmail_emails")

    assert connection.scalar(select(GmailEmail.id).where(GmailEmail.id == email_id)) == email_id

    command.upgrade(
        config,
        REVISION,
    )

    assert inspect(connection).has_table("gmail_email_classifications")

    count = connection.scalar(select(func.count()).select_from(GmailEmailClassification))

    assert count == 0
