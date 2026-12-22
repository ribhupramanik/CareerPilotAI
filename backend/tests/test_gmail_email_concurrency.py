import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from queue import Queue
from time import monotonic, sleep
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app.core.config import Settings
from app.core.encryption import TokenCipher
from app.db.session import create_database_engine
from app.gmail.content import GmailEmailContent
from app.gmail.encryption import GmailContentCipher
from app.models.connected_account import ConnectedAccount
from app.models.gmail_email import GmailEmail
from app.models.user import User
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email import GmailEmailRepository
from app.repositories.user import UserRepository


@pytest.fixture
def concurrency_engine():
    if os.getenv("CAREERPILOT_RUN_POSTGRES_INTEGRATION") != "1":
        pytest.skip("PostgreSQL integration tests are disabled")

    settings = Settings()

    assert settings.environment in {"development", "test"}
    assert settings.test_database_url is not None

    url = make_url(settings.test_database_url.get_secret_value())

    assert url.host in {"localhost", "127.0.0.1"}
    assert url.port == 5435
    assert url.database == "careerpilot_test"

    test_settings = settings.model_copy(
        update={
            "database_url": settings.test_database_url,
        }
    )

    engine = create_database_engine(test_settings)
    schema_name = f"gmail_concurrency_{uuid4().hex}"

    try:
        with engine.begin() as connection:
            database = connection.scalar(text("SELECT current_database()"))

            assert database == "careerpilot_test"

            connection.execute(CreateSchema(schema_name))

            scoped_connection = connection.execution_options(
                schema_translate_map={None: schema_name},
            )

            User.__table__.create(scoped_connection)
            ConnectedAccount.__table__.create(scoped_connection)
            GmailEmail.__table__.create(scoped_connection)

        scoped_engine = engine.execution_options(
            schema_translate_map={None: schema_name},
            isolation_level="READ COMMITTED",
        )

        try:
            yield scoped_engine

        finally:
            with engine.begin() as connection:
                connection.execute(DropSchema(schema_name, cascade=True))

    finally:
        engine.dispose()


@pytest.fixture
def email_cipher():
    return GmailContentCipher(TokenCipher(SecretStr(Fernet.generate_key().decode("ascii"))))


@pytest.fixture
def email_content():
    return GmailEmailContent(
        message_id="concurrent-message-001",
        thread_id="concurrent-thread-001",
        received_at=datetime(2026, 12, 22, 9, 0, tzinfo=UTC),
        label_ids=("INBOX",),
        subject="Application received",
        sender="Recruitment <jobs@example.com>",
        body_text="First transaction email content",
        snippet="Application received",
        body_truncated=False,
    )


def _create_account(session, user_id=None):
    identifier = uuid4().hex

    if user_id is None:
        user = UserRepository(session).create(
            email=f"{identifier}@example.com",
            display_name="Concurrency Test User",
        )

        user_id = user.id

    account = ConnectedAccountRepository(session).create(
        user_id=user_id,
        provider="google",
        provider_subject=f"google-{identifier}",
        email=f"{identifier}@example.com",
    )

    return user_id, account.id


def _save_in_separate_session(
    engine,
    cipher,
    user_id,
    account_id,
    content,
    backend_pids,
):
    with Session(engine) as session:
        session.execute(text("SET LOCAL lock_timeout = '20s'"))

        backend_pid = session.scalar(text("SELECT pg_backend_pid()"))

        backend_pids.put(backend_pid)

        repository = GmailEmailRepository(
            session,
            cipher,
        )

        result = repository.save(
            user_id=user_id,
            account_id=account_id,
            content=content,
        )

        session.commit()

        return result


def _wait_until_session_is_blocked(
    engine,
    blocked_pid,
    blocking_pid,
    timeout=8.0,
):
    deadline = monotonic() + timeout

    with engine.connect() as connection:
        while monotonic() < deadline:
            blockers = connection.scalar(
                text("SELECT pg_blocking_pids(:pid)"),
                {"pid": blocked_pid},
            )

            if blocking_pid in blockers:
                return True

            sleep(0.025)

    return False


@pytest.mark.parametrize(
    "first_commits",
    [True, False],
    ids=["first-commits", "first-rolls-back"],
)
def test_concurrent_gmail_email_persistence(
    concurrency_engine,
    email_cipher,
    email_content,
    first_commits,
):
    engine = concurrency_engine

    with Session(engine) as setup_session:
        user_id, account_id = _create_account(setup_session)

        setup_session.commit()

    second_content = replace(
        email_content,
        body_text="Second transaction email content",
    )

    backend_pids = Queue(maxsize=1)

    with ThreadPoolExecutor(max_workers=1) as executor:
        with Session(engine) as first_session:
            first_backend_pid = first_session.scalar(text("SELECT pg_backend_pid()"))

            first_repository = GmailEmailRepository(
                first_session,
                email_cipher,
            )

            first_result = first_repository.save(
                user_id=user_id,
                account_id=account_id,
                content=email_content,
            )

            assert first_result is not None
            assert first_result.created is True

            future = executor.submit(
                _save_in_separate_session,
                engine,
                email_cipher,
                user_id,
                account_id,
                second_content,
                backend_pids,
            )

            try:
                second_backend_pid = backend_pids.get(timeout=5)

                assert second_backend_pid != first_backend_pid

                assert _wait_until_session_is_blocked(
                    engine,
                    second_backend_pid,
                    first_backend_pid,
                )

                assert not future.done()

                if first_commits:
                    first_session.commit()
                else:
                    first_session.rollback()

            finally:
                first_session.rollback()

            second_result = future.result(timeout=10)

    assert second_result is not None

    if first_commits:
        assert second_result.created is False
        assert second_result.id == first_result.id

        expected_id = first_result.id
        expected_content = email_content

    else:
        assert second_result.created is True

        expected_id = second_result.id
        expected_content = second_content

    with Session(engine) as verification_session:
        count = verification_session.scalar(select(func.count()).select_from(GmailEmail))

        assert count == 1

        repository = GmailEmailRepository(
            verification_session,
            email_cipher,
        )

        stored = repository.get_by_message_id(
            user_id=user_id,
            account_id=account_id,
            message_id=email_content.message_id,
        )

        assert stored is not None
        assert stored.id == expected_id
        assert stored.content == expected_content


def test_distinct_accounts_can_store_emails_concurrently(
    concurrency_engine,
    email_cipher,
    email_content,
):
    engine = concurrency_engine

    with Session(engine) as setup_session:
        user_id, first_account_id = _create_account(setup_session)

        _, second_account_id = _create_account(
            setup_session,
            user_id=user_id,
        )

        setup_session.commit()

    with Session(engine) as first_session:
        first_repository = GmailEmailRepository(
            first_session,
            email_cipher,
        )

        first_result = first_repository.save(
            user_id=user_id,
            account_id=first_account_id,
            content=email_content,
        )

        assert first_result is not None
        assert first_result.created is True

        with Session(engine) as second_session:
            second_session.execute(text("SET LOCAL lock_timeout = '2s'"))

            second_repository = GmailEmailRepository(
                second_session,
                email_cipher,
            )

            second_result = second_repository.save(
                user_id=user_id,
                account_id=second_account_id,
                content=email_content,
            )

            assert second_result is not None
            assert second_result.created is True
            assert second_result.id != first_result.id

            second_session.commit()

        first_session.commit()

    with Session(engine) as verification_session:
        count = verification_session.scalar(select(func.count()).select_from(GmailEmail))

        assert count == 2
