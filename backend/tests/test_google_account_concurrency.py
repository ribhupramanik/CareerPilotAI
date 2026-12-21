import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from queue import Queue
from time import monotonic, sleep
from uuid import uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app.auth.google_account_service import (
    GoogleAccountError,
    GoogleAccountService,
)
from app.auth.google_identity import GoogleIdentity
from app.core.config import Settings
from app.db.session import create_database_engine
from app.models.connected_account import ConnectedAccount
from app.models.login_identity import LoginIdentity
from app.models.user import User


@pytest.fixture
def account_concurrency_engine():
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

    schema_name = f"account_concurrency_{uuid4().hex}"

    try:
        with engine.begin() as connection:
            database = connection.execute(text("SELECT current_database()")).scalar_one()

            assert database == "careerpilot_test"

            connection.execute(CreateSchema(schema_name))

            scoped_connection = connection.execution_options(
                schema_translate_map={None: schema_name},
            )

            User.__table__.create(scoped_connection)
            ConnectedAccount.__table__.create(scoped_connection)
            LoginIdentity.__table__.create(scoped_connection)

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
def google_identity():
    return GoogleIdentity(
        subject="concurrent-google-subject",
        email="concurrent-candidate@example.com",
        display_name="Concurrent Candidate",
    )


def sign_in_from_separate_session(
    engine,
    identity,
    backend_pids,
):
    with Session(engine) as session:
        session.execute(text("SET LOCAL lock_timeout = '20s'"))

        backend_pid = session.scalar(text("SELECT pg_backend_pid()"))

        backend_pids.put(backend_pid)

        service = GoogleAccountService(session)

        result = service.sign_in(identity)

        session.commit()

        return result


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
    "scenario",
    [
        "same-account",
        "changed-email",
        "email-collision",
        "first-rolls-back",
    ],
)
def test_concurrent_google_sign_in(
    account_concurrency_engine,
    google_identity,
    scenario,
):
    engine = account_concurrency_engine

    first_identity = google_identity
    second_identity = google_identity

    if scenario == "changed-email":
        second_identity = replace(
            google_identity,
            email="updated-concurrent@example.com",
        )

    if scenario == "email-collision":
        second_identity = replace(
            google_identity,
            subject="different-concurrent-subject",
        )

    backend_pids = Queue(maxsize=1)
    second_result = None

    with ThreadPoolExecutor(max_workers=1) as executor:
        with Session(engine) as first_session:
            first_backend_pid = first_session.scalar(text("SELECT pg_backend_pid()"))

            first_service = GoogleAccountService(
                first_session,
            )

            first_result = first_service.sign_in(
                first_identity,
            )

            assert first_result.is_new_user is True

            future = executor.submit(
                sign_in_from_separate_session,
                engine,
                second_identity,
                backend_pids,
            )

            try:
                second_backend_pid = backend_pids.get(
                    timeout=5,
                )

                assert second_backend_pid != first_backend_pid

                assert wait_until_session_is_blocked(
                    engine,
                    second_backend_pid,
                    first_backend_pid,
                )

                assert not future.done()

                if scenario == "first-rolls-back":
                    first_session.rollback()
                else:
                    first_session.commit()
            finally:
                first_session.rollback()

            if scenario == "email-collision":
                with pytest.raises(GoogleAccountError):
                    future.result(timeout=10)
            else:
                second_result = future.result(
                    timeout=10,
                )

    if scenario == "first-rolls-back":
        assert second_result is not None
        assert second_result.is_new_user is True

        expected_user_id = second_result.user_id
        expected_account_id = second_result.connected_account_id

        assert expected_user_id != first_result.user_id
    else:
        expected_user_id = first_result.user_id
        expected_account_id = first_result.connected_account_id

        if scenario != "email-collision":
            assert second_result is not None
            assert second_result.is_new_user is False
            assert second_result.user_id == expected_user_id

            assert second_result.connected_account_id == expected_account_id

    with Session(engine) as verification_session:
        users = verification_session.scalars(select(User)).all()

        accounts = verification_session.scalars(select(ConnectedAccount)).all()

        login_identities = verification_session.scalars(select(LoginIdentity)).all()

        assert len(users) == 1
        assert len(accounts) == 1
        assert len(login_identities) == 1

        assert users[0].id == expected_user_id
        assert accounts[0].id == expected_account_id
        assert accounts[0].user_id == expected_user_id

        assert login_identities[0].connected_account_id == expected_account_id

        assert accounts[0].provider_subject == first_identity.subject
        assert users[0].email == first_identity.email

        expected_email = (
            second_identity.email if scenario == "changed-email" else first_identity.email
        )

        assert accounts[0].email == expected_email


def link_account_from_separate_session(
    engine,
    user_id,
    identity,
    backend_pids,
):
    with Session(engine) as session:
        session.execute(text("SET LOCAL lock_timeout = '20s'"))

        backend_pid = session.scalar(text("SELECT pg_backend_pid()"))

        backend_pids.put(backend_pid)

        service = GoogleAccountService(session)

        result = service.link_account(
            user_id=user_id,
            identity=identity,
        )

        session.commit()

        return result


@pytest.mark.parametrize(
    "same_owner",
    [True, False],
    ids=["same-owner", "different-owners"],
)
@pytest.mark.parametrize(
    "first_commits",
    [True, False],
    ids=["first-commits", "first-rolls-back"],
)
def test_concurrent_google_account_linking(
    account_concurrency_engine,
    google_identity,
    same_owner,
    first_commits,
):
    engine = account_concurrency_engine

    another_identity = GoogleIdentity(
        subject="another-concurrent-owner",
        email="another-concurrent-owner@example.com",
        display_name="Another Owner",
    )

    integration_identity = GoogleIdentity(
        subject="shared-concurrent-integration-subject",
        email="shared-integration@example.com",
        display_name=None,
    )

    with Session(engine) as setup_session:
        service = GoogleAccountService(setup_session)

        first_user = service.sign_in(google_identity)
        second_user = service.sign_in(another_identity)

        setup_session.commit()

    first_owner_id = first_user.user_id

    second_owner_id = first_user.user_id if same_owner else second_user.user_id

    backend_pids = Queue(maxsize=1)
    second_result = None

    with ThreadPoolExecutor(max_workers=1) as executor:
        with Session(engine) as first_session:
            first_backend_pid = first_session.scalar(text("SELECT pg_backend_pid()"))

            service = GoogleAccountService(first_session)

            first_result = service.link_account(
                user_id=first_owner_id,
                identity=integration_identity,
            )

            assert first_result.is_new_account is True

            future = executor.submit(
                link_account_from_separate_session,
                engine,
                second_owner_id,
                integration_identity,
                backend_pids,
            )

            try:
                second_backend_pid = backend_pids.get(
                    timeout=5,
                )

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

            if first_commits and not same_owner:
                with pytest.raises(GoogleAccountError):
                    future.result(timeout=10)
            else:
                second_result = future.result(
                    timeout=10,
                )

    if first_commits:
        expected_owner_id = first_owner_id
        expected_account_id = first_result.connected_account_id

        if same_owner:
            assert second_result is not None
            assert second_result.is_new_account is False

            assert second_result.connected_account_id == expected_account_id
    else:
        assert second_result is not None
        assert second_result.is_new_account is True

        expected_owner_id = second_owner_id
        expected_account_id = second_result.connected_account_id

        assert expected_account_id != first_result.connected_account_id

    with Session(engine) as verification_session:
        users = verification_session.scalars(select(User)).all()

        accounts = verification_session.scalars(select(ConnectedAccount)).all()

        login_identities = verification_session.scalars(select(LoginIdentity)).all()

        assert len(users) == 2
        assert len(accounts) == 3
        assert len(login_identities) == 2

        linked_account = verification_session.scalars(
            select(ConnectedAccount).where(
                ConnectedAccount.provider == "google",
                ConnectedAccount.provider_subject == integration_identity.subject,
            )
        ).one()

        assert linked_account.id == expected_account_id
        assert linked_account.user_id == expected_owner_id
        assert linked_account.email == integration_identity.email

        assert (
            verification_session.get(
                LoginIdentity,
                linked_account.id,
            )
            is None
        )
