from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import delete, func, insert, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from app.db.migrations import create_alembic_config
from app.models import (
    ConnectedAccount,
    GmailApplicationProposal,
    GmailEmail,
    GmailEmailClassification,
    User,
)
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.user import UserRepository

REVISION = "0010_application_proposals"
PREVIOUS_REVISION = "0009_email_classifications"

REVIEWED_AT = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)

ELIGIBLE_CATEGORIES = [
    "application_acknowledgement",
    "application_update",
    "interview_invitation",
    "interview_update",
    "assessment",
    "rejection",
    "offer",
]


@pytest.fixture
def proposal_connection(
    gmail_email_classification_connection,
):
    connection = gmail_email_classification_connection

    assert not inspect(connection).has_table("gmail_application_proposals")

    config = create_alembic_config()
    config.attributes["connection"] = connection

    command.upgrade(config, REVISION)

    return connection


@pytest.fixture
def proposal_session(proposal_connection):
    with Session(
        bind=proposal_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        yield session


def _create_email(
    session,
    *,
    classified=True,
    category="application_acknowledgement",
    review_status="pending",
):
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
        encrypted_content="synthetic-email-ciphertext",
    )

    session.add(email)
    session.flush()

    if classified:
        classification = GmailEmailClassification(
            gmail_email_id=email.id,
            predicted_category=category,
            model_name="synthetic-classification-model",
            prompt_version="2",
            prompt_sha256="a" * 64,
            review_status=review_status,
            reviewed_category=(category if review_status == "reviewed" else None),
            reviewed_at=(REVIEWED_AT if review_status == "reviewed" else None),
        )

        session.add(classification)
        session.flush()

    return user.id, account.id, email.id


def _proposal_values(email_id, **overrides):
    values = {
        "gmail_email_id": email_id,
        "encrypted_proposal": "synthetic-proposal-ciphertext",
        "source_category": "application_acknowledgement",
        "source_review_status": "pending",
        "source_reviewed_at": None,
        "model_name": "synthetic-extraction-model",
        "prompt_version": "2",
        "prompt_sha256": "b" * 64,
        "validator_version": "1",
    }

    values.update(overrides)

    return values


def _create_proposal(session, email_id, **overrides):
    proposal = GmailApplicationProposal(**_proposal_values(email_id, **overrides))

    session.add(proposal)
    session.flush()

    return proposal


@pytest.mark.parametrize("category", ELIGIBLE_CATEGORIES)
@pytest.mark.parametrize(
    "review_status",
    ["pending", "reviewed"],
)
def test_proposal_can_be_persisted(
    proposal_session,
    category,
    review_status,
):
    session = proposal_session

    _, _, email_id = _create_email(
        session,
        category=category,
        review_status=review_status,
    )

    reviewed_at = REVIEWED_AT if review_status == "reviewed" else None

    _create_proposal(
        session,
        email_id,
        source_category=category,
        source_review_status=review_status,
        source_reviewed_at=reviewed_at,
    )

    session.expire_all()

    stored = session.get(
        GmailApplicationProposal,
        email_id,
    )

    assert stored is not None
    assert stored.gmail_email_id == email_id
    assert stored.encrypted_proposal == ("synthetic-proposal-ciphertext")

    assert stored.source_category == category
    assert stored.source_review_status == review_status
    assert stored.source_reviewed_at == reviewed_at

    assert stored.model_name == "synthetic-extraction-model"
    assert stored.prompt_version == "2"
    assert stored.prompt_sha256 == "b" * 64
    assert stored.validator_version == "1"

    assert stored.extracted_at.utcoffset() is not None


def test_database_rejects_duplicate_proposal(
    proposal_session,
):
    session = proposal_session

    _, _, email_id = _create_email(session)

    _create_proposal(session, email_id)

    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.execute(insert(GmailApplicationProposal).values(**_proposal_values(email_id)))

    assert error.value.orig.diag.constraint_name == ("pk_gmail_application_proposals")


@pytest.mark.parametrize(
    "email_exists",
    [True, False],
)
def test_database_rejects_proposal_without_classification(
    proposal_session,
    email_exists,
):
    session = proposal_session

    if email_exists:
        _, _, email_id = _create_email(
            session,
            classified=False,
        )
    else:
        email_id = uuid4()

    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.execute(insert(GmailApplicationProposal).values(**_proposal_values(email_id)))

    assert error.value.orig.sqlstate == "23503"


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        (
            {"encrypted_proposal": ""},
            "encrypted_proposal_not_empty",
        ),
        (
            {"encrypted_proposal": "   "},
            "encrypted_proposal_not_empty",
        ),
        (
            {"source_category": "recruiter_outreach"},
            "source_category_supported",
        ),
        (
            {"source_category": "other"},
            "source_category_supported",
        ),
        (
            {"source_category": "uncertain"},
            "source_category_supported",
        ),
        (
            {"source_category": "unsupported"},
            "source_category_supported",
        ),
        (
            {"source_review_status": "approved"},
            "source_review_status_supported",
        ),
        (
            {
                "source_review_status": "pending",
                "source_reviewed_at": REVIEWED_AT,
            },
            "source_review_state_consistent",
        ),
        (
            {"source_review_status": "reviewed"},
            "source_review_state_consistent",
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
            {"prompt_sha256": "A" * 64},
            "prompt_sha256_format",
        ),
        (
            {"prompt_sha256": "z" * 64},
            "prompt_sha256_format",
        ),
        (
            {"validator_version": ""},
            "validator_version_not_empty",
        ),
        (
            {"validator_version": "   "},
            "validator_version_not_empty",
        ),
    ],
)
def test_database_rejects_invalid_proposal_values(
    proposal_session,
    overrides,
    constraint,
):
    session = proposal_session

    _, _, email_id = _create_email(session)

    values = _proposal_values(
        email_id,
        **overrides,
    )

    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.execute(insert(GmailApplicationProposal).values(**values))

    assert error.value.orig.diag.constraint_name == (f"ck_gmail_application_proposals_{constraint}")


@pytest.mark.parametrize(
    "field",
    [
        "gmail_email_id",
        "encrypted_proposal",
        "source_category",
        "source_review_status",
        "model_name",
        "prompt_version",
        "prompt_sha256",
        "validator_version",
        "extracted_at",
    ],
)
def test_database_rejects_missing_required_proposal_values(
    proposal_session,
    field,
):
    session = proposal_session

    _, _, email_id = _create_email(session)

    values = _proposal_values(email_id)
    values[field] = None

    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.execute(insert(GmailApplicationProposal).values(**values))

    assert error.value.orig.sqlstate == "23502"


@pytest.mark.parametrize(
    "parent",
    [
        "classification",
        "email",
        "account",
        "user",
    ],
)
def test_deletion_removes_only_related_proposals(
    proposal_session,
    parent,
):
    session = proposal_session

    user_id, account_id, email_id = _create_email(session)

    _, _, other_email_id = _create_email(session)

    _create_proposal(session, email_id)
    _create_proposal(session, other_email_id)

    if parent == "classification":
        statement = delete(GmailEmailClassification).where(
            GmailEmailClassification.gmail_email_id == email_id
        )
    elif parent == "email":
        statement = delete(GmailEmail).where(GmailEmail.id == email_id)
    elif parent == "account":
        statement = delete(ConnectedAccount).where(ConnectedAccount.id == account_id)
    else:
        statement = delete(User).where(User.id == user_id)

    session.execute(statement)

    remaining = session.scalars(select(GmailApplicationProposal.gmail_email_id)).all()

    assert remaining == [other_email_id]


def test_database_creates_required_proposal_constraints(
    proposal_connection,
):
    inspector = inspect(proposal_connection)

    table = "gmail_application_proposals"

    primary_key = inspector.get_pk_constraint(table)

    assert primary_key["constrained_columns"] == ["gmail_email_id"]

    foreign_keys = inspector.get_foreign_keys(table)

    assert len(foreign_keys) == 1

    foreign_key = foreign_keys[0]

    assert foreign_key["constrained_columns"] == ["gmail_email_id"]

    assert foreign_key["referred_table"] == ("gmail_email_classifications")

    assert foreign_key["referred_columns"] == ["gmail_email_id"]

    assert foreign_key["options"]["ondelete"] == "CASCADE"

    constraints = {constraint["name"] for constraint in inspector.get_check_constraints(table)}

    expected_constraints = {
        f"ck_gmail_application_proposals_{name}"
        for name in [
            "encrypted_proposal_not_empty",
            "source_category_supported",
            "source_review_status_supported",
            "source_review_state_consistent",
            "model_name_not_empty",
            "prompt_version_not_empty",
            "prompt_sha256_format",
            "validator_version_not_empty",
        ]
    }

    assert constraints == expected_constraints

    indexes = {index["name"]: index for index in inspector.get_indexes(table)}

    queue_index = indexes["ix_gmail_application_proposals_extracted_at_email"]

    assert queue_index["column_names"] == [
        "extracted_at",
        "gmail_email_id",
    ]

    assert queue_index["unique"] is False


def test_proposal_migration_preserves_existing_classifications(
    gmail_email_classification_connection,
):
    connection = gmail_email_classification_connection

    with Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        _, _, email_id = _create_email(session)

        session.commit()

    config = create_alembic_config()
    config.attributes["connection"] = connection

    command.upgrade(config, REVISION)

    assert inspect(connection).has_table("gmail_application_proposals")

    with Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    ) as session:
        _create_proposal(session, email_id)

        session.commit()

    command.downgrade(config, PREVIOUS_REVISION)

    inspector = inspect(connection)

    assert not inspector.has_table("gmail_application_proposals")

    assert inspector.has_table("gmail_emails")
    assert inspector.has_table("gmail_email_classifications")

    assert connection.scalar(select(GmailEmail.id).where(GmailEmail.id == email_id)) == email_id

    assert (
        connection.scalar(
            select(GmailEmailClassification.gmail_email_id).where(
                GmailEmailClassification.gmail_email_id == email_id
            )
        )
        == email_id
    )

    command.upgrade(config, REVISION)

    assert inspect(connection).has_table("gmail_application_proposals")

    count = connection.scalar(select(func.count()).select_from(GmailApplicationProposal))

    assert count == 0
