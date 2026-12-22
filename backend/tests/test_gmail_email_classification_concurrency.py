from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from queue import Queue
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app.gmail.classification import EmailCategory
from app.models.connected_account import ConnectedAccount
from app.models.gmail_email import GmailEmail
from app.models.gmail_email_classification import GmailEmailClassification
from app.models.user import User
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationRepository,
)
from app.repositories.user import UserRepository


@pytest.fixture
def concurrent_classification_context(
    gmail_email_classification_connection,
):
    schema = f"classification_test_{uuid4().hex}"

    engine = gmail_email_classification_connection.engine.execution_options(
        schema_translate_map={None: schema},
    )

    with engine.begin() as connection:
        database = connection.execute(text("SELECT current_database()")).scalar_one()

        assert database == "careerpilot_test"

        connection.execute(CreateSchema(schema))

        GmailEmail.metadata.create_all(
            connection,
            tables=[
                User.__table__,
                ConnectedAccount.__table__,
                GmailEmail.__table__,
                GmailEmailClassification.__table__,
            ],
        )

    try:
        with Session(
            bind=engine,
            expire_on_commit=False,
        ) as session:
            user = UserRepository(session).create(
                email="concurrent-owner@example.com",
                display_name="Concurrent Owner",
            )

            account = ConnectedAccountRepository(session).create(
                user_id=user.id,
                provider="google",
                provider_subject="concurrent-classification-owner",
                email="concurrent-owner@example.com",
            )

            email = GmailEmail(
                id=uuid4(),
                connected_account_id=account.id,
                gmail_message_id="concurrent-message",
                gmail_thread_id="concurrent-thread",
                received_at=datetime.now(UTC),
                encrypted_content="test-encrypted-content",
            )

            session.add(email)
            session.flush()

            context = SimpleNamespace(
                engine=engine,
                user_id=user.id,
                account_id=account.id,
                email_id=email.id,
            )

            session.commit()

        yield context

    finally:
        with engine.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))


def save_prediction(
    context,
    repository,
    *,
    category,
    model_name,
):
    return repository.save_prediction(
        user_id=context.user_id,
        account_id=context.account_id,
        email_id=context.email_id,
        predicted_category=category,
        model_name=model_name,
        prompt_version="2",
        prompt_sha256="a" * 64,
    )


def review_prediction(
    context,
    repository,
    *,
    category,
):
    return repository.review(
        user_id=context.user_id,
        account_id=context.account_id,
        email_id=context.email_id,
        reviewed_category=category,
    )


def get_classification(context):
    with Session(bind=context.engine) as session:
        return GmailEmailClassificationRepository(session).get_by_email_id(
            user_id=context.user_id,
            account_id=context.account_id,
            email_id=context.email_id,
        )


def wait_for_blocking(
    session,
    *,
    blocked_pid,
    blocker_pid,
):
    deadline = monotonic() + 5

    while monotonic() < deadline:
        blocking_pids = session.execute(
            text("SELECT pg_blocking_pids(:pid)"),
            {"pid": blocked_pid},
        ).scalar_one()

        if blocker_pid in blocking_pids:
            return

        sleep(0.02)

    pytest.fail("Second transaction was not blocked by the first transaction")


def run_concurrent_operations(
    context,
    *,
    first_operation,
    second_operation,
    commit_first=True,
):
    worker_pids = Queue()

    def execute_second_operation():
        with Session(
            bind=context.engine,
            expire_on_commit=False,
        ) as session:
            session.execute(text("SET LOCAL lock_timeout = '10s'"))

            session.execute(text("SET LOCAL statement_timeout = '15s'"))

            pid = session.execute(text("SELECT pg_backend_pid()")).scalar_one()

            worker_pids.put(pid)

            result = second_operation(GmailEmailClassificationRepository(session))

            session.commit()

            return result

    with (
        Session(
            bind=context.engine,
            expire_on_commit=False,
        ) as first_session,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        try:
            first_result = first_operation(GmailEmailClassificationRepository(first_session))

            first_pid = first_session.execute(text("SELECT pg_backend_pid()")).scalar_one()

            future = executor.submit(execute_second_operation)

            second_pid = worker_pids.get(timeout=5)

            assert first_pid != second_pid

            wait_for_blocking(
                first_session,
                blocked_pid=second_pid,
                blocker_pid=first_pid,
            )

            if commit_first:
                first_session.commit()
            else:
                first_session.rollback()

            second_result = future.result(timeout=15)

            return first_result, second_result

        finally:
            first_session.rollback()


@pytest.mark.parametrize("commit_first", [True, False])
def test_concurrent_predictions_preserve_first_committed_prediction(
    concurrent_classification_context,
    commit_first,
):
    context = concurrent_classification_context

    first, second = run_concurrent_operations(
        context,
        first_operation=lambda repository: save_prediction(
            context,
            repository,
            category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
            model_name="first-model",
        ),
        second_operation=lambda repository: save_prediction(
            context,
            repository,
            category=EmailCategory.INTERVIEW_INVITATION,
            model_name="second-model",
        ),
        commit_first=commit_first,
    )

    assert first is not None
    assert first.created is True

    assert second is not None
    assert second.created is not commit_first

    stored = get_classification(context)

    assert stored is not None
    assert stored.review_status == "pending"
    assert stored.reviewed_category is None
    assert stored.reviewed_at is None

    if commit_first:
        assert stored.predicted_category is EmailCategory.APPLICATION_ACKNOWLEDGEMENT

        assert stored.model_name == "first-model"
    else:
        assert stored.predicted_category is EmailCategory.INTERVIEW_INVITATION

        assert stored.model_name == "second-model"


@pytest.mark.parametrize(
    "second_category",
    [
        EmailCategory.APPLICATION_UPDATE,
        EmailCategory.INTERVIEW_INVITATION,
    ],
)
def test_concurrent_reviews_preserve_consistent_review_state(
    concurrent_classification_context,
    second_category,
):
    context = concurrent_classification_context

    with Session(bind=context.engine) as session:
        result = save_prediction(
            context,
            GmailEmailClassificationRepository(session),
            category=EmailCategory.APPLICATION_ACKNOWLEDGEMENT,
            model_name="original-model",
        )

        assert result is not None
        assert result.created is True

        session.commit()

    original = get_classification(context)

    first, second = run_concurrent_operations(
        context,
        first_operation=lambda repository: review_prediction(
            context,
            repository,
            category=EmailCategory.APPLICATION_UPDATE,
        ),
        second_operation=lambda repository: review_prediction(
            context,
            repository,
            category=second_category,
        ),
    )

    assert first is not None
    assert second is not None

    assert first.review_status == "reviewed"
    assert second.review_status == "reviewed"

    assert first.reviewed_category is EmailCategory.APPLICATION_UPDATE
    assert second.reviewed_category is second_category

    assert first.reviewed_at is not None
    assert second.reviewed_at is not None

    if second_category is EmailCategory.APPLICATION_UPDATE:
        assert second == first
    else:
        assert second.reviewed_at > first.reviewed_at

    stored = get_classification(context)

    assert stored == second
    assert stored.predicted_category is original.predicted_category
    assert stored.model_name == original.model_name
    assert stored.prompt_version == original.prompt_version
    assert stored.prompt_sha256 == original.prompt_sha256
    assert stored.classified_at == original.classified_at
