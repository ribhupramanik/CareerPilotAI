import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from queue import Queue
from time import monotonic, sleep
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app.auth.google_oauth import (
    GoogleAuthorizationRequest,
    GoogleOAuthPurpose,
)
from app.core.config import Settings
from app.core.encryption import TokenCipher
from app.db.session import create_database_engine
from app.models.oauth_transaction import OAuthTransaction
from app.models.user import User
from app.repositories.oauth_transaction import OAuthTransactionRepository

BROWSER_SESSION_ID = "concurrency-test-browser"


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
    schema_name = f"oauth_concurrency_{uuid4().hex}"

    try:
        with engine.begin() as connection:
            database = connection.execute(text("SELECT current_database()")).scalar_one()

            assert database == "careerpilot_test"

            connection.execute(CreateSchema(schema_name))

            scoped_connection = connection.execution_options(
                schema_translate_map={None: schema_name},
            )

            User.__table__.create(scoped_connection)
            OAuthTransaction.__table__.create(scoped_connection)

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
def token_cipher():
    return TokenCipher(SecretStr(Fernet.generate_key().decode("ascii")))


@pytest.fixture
def authorization_request():
    return GoogleAuthorizationRequest(
        authorization_url="https://accounts.google.com/o/oauth2/v2/auth",
        state=uuid4().hex,
        nonce=uuid4().hex,
        code_verifier=SecretStr("v" * 64),
        purpose=GoogleOAuthPurpose.SIGN_IN,
        expires_at=datetime.now(UTC) + timedelta(minutes=9),
    )


def consume_in_separate_session(
    engine,
    token_cipher,
    authorization,
    backend_pids,
):
    with Session(engine) as session:
        session.execute(text("SET LOCAL lock_timeout = '20s'"))

        backend_pid = session.scalar(text("SELECT pg_backend_pid()"))

        backend_pids.put(backend_pid)

        repository = OAuthTransactionRepository(
            session,
            token_cipher,
        )

        consumed = repository.consume(
            state=authorization.state,
            browser_session_id=BROWSER_SESSION_ID,
        )

        session.commit()

        return consumed


def wait_until_session_is_blocked(
    engine,
    blocked_pid,
    blocking_pid,
    timeout=8.0,
):
    deadline = monotonic() + timeout

    with engine.connect() as connection:
        while monotonic() < deadline:
            blockers = connection.execute(
                text("SELECT pg_blocking_pids(:pid)"),
                {"pid": blocked_pid},
            ).scalar_one()

            if blocking_pid in blockers:
                return True

            sleep(0.025)

    return False


@pytest.mark.parametrize(
    "first_commits",
    [True, False],
    ids=["first-commits", "first-rolls-back"],
)
def test_concurrent_oauth_transaction_consumption(
    concurrency_engine,
    token_cipher,
    authorization_request,
    first_commits,
):
    engine = concurrency_engine
    authorization = authorization_request

    with Session(engine) as setup_session:
        repository = OAuthTransactionRepository(
            setup_session,
            token_cipher,
        )

        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )

        setup_session.commit()

    backend_pids = Queue(maxsize=1)

    with ThreadPoolExecutor(max_workers=1) as executor:
        with Session(engine) as first_session:
            first_backend_pid = first_session.scalar(text("SELECT pg_backend_pid()"))

            first_repository = OAuthTransactionRepository(
                first_session,
                token_cipher,
            )

            first_consumption = first_repository.consume(
                state=authorization.state,
                browser_session_id=BROWSER_SESSION_ID,
            )

            assert first_consumption is not None

            future = executor.submit(
                consume_in_separate_session,
                engine,
                token_cipher,
                authorization,
                backend_pids,
            )

            try:
                second_backend_pid = backend_pids.get(timeout=5)

                assert second_backend_pid != first_backend_pid

                assert wait_until_session_is_blocked(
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

            second_consumption = future.result(timeout=10)

    if first_commits:
        assert second_consumption is None
    else:
        assert second_consumption is not None

        assert second_consumption.code_verifier == authorization.code_verifier

        assert second_consumption.purpose == GoogleOAuthPurpose.SIGN_IN

    with Session(engine) as verification_session:
        repository = OAuthTransactionRepository(
            verification_session,
            token_cipher,
        )

        assert (
            repository.consume(
                state=authorization.state,
                browser_session_id=BROWSER_SESSION_ID,
            )
            is None
        )


def test_expired_transaction_cleanup_skips_locked_transactions(
    concurrency_engine,
    token_cipher,
    authorization_request,
    monkeypatch,
):
    engine = concurrency_engine

    another_authorization = replace(
        authorization_request,
        state="another-cleanup-transaction",
    )

    locked_digest = hashlib.sha256(authorization_request.state.encode("utf-8")).hexdigest()

    with Session(engine) as setup_session:
        repository = OAuthTransactionRepository(
            setup_session,
            token_cipher,
        )

        for authorization in (
            authorization_request,
            another_authorization,
        ):
            repository.create(
                authorization,
                browser_session_id=BROWSER_SESSION_ID,
            )

        setup_session.commit()

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return authorization_request.expires_at

    monkeypatch.setattr(
        "app.repositories.oauth_transaction.datetime",
        FrozenDatetime,
    )

    with Session(engine) as locking_session:
        locked_transaction = locking_session.scalar(
            select(OAuthTransaction)
            .where(
                OAuthTransaction.state_digest == locked_digest,
            )
            .with_for_update()
        )

        assert locked_transaction is not None

        with Session(engine) as cleanup_session:
            cleanup_session.execute(text("SET LOCAL lock_timeout = '2s'"))

            repository = OAuthTransactionRepository(
                cleanup_session,
                token_cipher,
            )

            assert repository.delete_expired() == 1

            assert (
                cleanup_session.get(
                    OAuthTransaction,
                    locked_digest,
                )
                is not None
            )

            cleanup_session.commit()

        locking_session.rollback()

    with Session(engine) as final_session:
        repository = OAuthTransactionRepository(
            final_session,
            token_cipher,
        )

        assert repository.delete_expired() == 1
        assert repository.delete_expired() == 0

        final_session.commit()
