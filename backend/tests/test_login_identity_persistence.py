from uuid import uuid4

import pytest
from alembic.runtime.migration import MigrationContext
from sqlalchemy import insert, inspect, select
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.db.migrations import create_alembic_config
from app.models.connected_account import ConnectedAccount
from app.models.login_identity import LoginIdentity
from app.models.user import User

REVISION = "0006_create_login_identities"
PREVIOUS_REVISION = "0005_create_oauth_transactions"


def create_user(session):
    user = User(
        email=f"{uuid4()}@example.com",
    )

    session.add(user)
    session.flush()

    return user


def create_connected_account(session, user_id):
    account = ConnectedAccount(
        user_id=user_id,
        provider="google",
        provider_subject=str(uuid4()),
        email=f"{uuid4()}@example.com",
    )

    session.add(account)
    session.flush()

    return account


def create_login_identity(session, account_id):
    identity = LoginIdentity(
        connected_account_id=account_id,
    )

    session.add(identity)
    session.flush()

    return identity


@pytest.fixture
def user(login_identity_session):
    return create_user(login_identity_session)


@pytest.fixture
def connected_account(login_identity_session, user):
    return create_connected_account(
        login_identity_session,
        user.id,
    )


def test_login_identity_can_be_persisted_and_retrieved(
    login_identity_session,
    connected_account,
):
    session = login_identity_session
    account_id = connected_account.id

    create_login_identity(session, account_id)

    session.expunge_all()

    stored = session.get(LoginIdentity, account_id)

    assert stored is not None
    assert stored.connected_account_id == account_id
    assert stored.created_at is not None
    assert stored.created_at.tzinfo is not None


def test_connected_account_does_not_require_login_identity(
    login_identity_session,
    connected_account,
):
    session = login_identity_session
    account_id = connected_account.id

    session.expunge_all()

    assert session.get(ConnectedAccount, account_id) is not None
    assert session.get(LoginIdentity, account_id) is None


def test_database_rejects_duplicate_login_identity(
    login_identity_session,
    connected_account,
):
    session = login_identity_session
    account_id = connected_account.id

    create_login_identity(session, account_id)

    session.expunge_all()

    session.add(
        LoginIdentity(
            connected_account_id=account_id,
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == ("pk_login_identities")

    session.rollback()


def test_database_rejects_login_identity_for_nonexistent_account(
    login_identity_session,
):
    session = login_identity_session

    session.add(
        LoginIdentity(
            connected_account_id=uuid4(),
        )
    )

    with pytest.raises(IntegrityError) as error:
        session.flush()

    assert error.value.orig.diag.constraint_name == (
        "fk_login_identities_connected_account_id_connected_accounts"
    )

    session.rollback()


def test_deleting_connected_account_removes_only_its_login_identity(
    login_identity_session,
    connected_account,
    user,
):
    session = login_identity_session

    another_account = create_connected_account(
        session,
        user.id,
    )

    first_account_id = connected_account.id
    second_account_id = another_account.id

    create_login_identity(session, first_account_id)
    create_login_identity(session, second_account_id)

    session.delete(connected_account)
    session.flush()
    session.expunge_all()

    assert session.get(LoginIdentity, first_account_id) is None
    assert session.get(LoginIdentity, second_account_id) is not None

    assert (
        session.get(
            ConnectedAccount,
            second_account_id,
        )
        is not None
    )


def test_deleting_user_removes_only_their_login_identities(
    login_identity_session,
    connected_account,
    user,
):
    session = login_identity_session

    another_user = create_user(session)

    another_account = create_connected_account(
        session,
        another_user.id,
    )

    first_account_id = connected_account.id
    second_account_id = another_account.id
    another_user_id = another_user.id

    create_login_identity(session, first_account_id)
    create_login_identity(session, second_account_id)

    session.delete(user)
    session.flush()
    session.expunge_all()

    assert session.get(LoginIdentity, first_account_id) is None
    assert session.get(LoginIdentity, second_account_id) is not None
    assert session.get(User, another_user_id) is not None


def test_removing_login_identity_preserves_connected_account(
    login_identity_session,
    connected_account,
    user,
):
    session = login_identity_session

    account_id = connected_account.id
    user_id = user.id

    identity = create_login_identity(
        session,
        account_id,
    )

    session.delete(identity)
    session.flush()
    session.expunge_all()

    assert session.get(LoginIdentity, account_id) is None
    assert session.get(ConnectedAccount, account_id) is not None
    assert session.get(User, user_id) is not None


def test_login_identity_migration_can_be_downgraded(
    login_identity_connection,
):
    connection = login_identity_connection

    config = create_alembic_config()
    config.attributes["connection"] = connection

    assert MigrationContext.configure(connection).get_current_revision() == REVISION

    user_id = uuid4()
    account_id = uuid4()

    connection.execute(
        insert(User.__table__).values(
            id=user_id,
            email="migration-test@example.com",
        )
    )

    connection.execute(
        insert(ConnectedAccount.__table__).values(
            id=account_id,
            user_id=user_id,
            provider="google",
            provider_subject="migration-test-subject",
            email="migration-test@example.com",
        )
    )

    connection.execute(
        insert(LoginIdentity.__table__).values(
            connected_account_id=account_id,
        )
    )

    command.downgrade(config, PREVIOUS_REVISION)

    inspector = inspect(connection)

    assert not inspector.has_table("login_identities")

    for table in (
        "users",
        "connected_accounts",
        "oauth_credentials",
        "oauth_transactions",
    ):
        assert inspector.has_table(table)

    assert (
        connection.scalar(
            select(ConnectedAccount.__table__.c.id).where(
                ConnectedAccount.__table__.c.id == account_id
            )
        )
        == account_id
    )

    assert MigrationContext.configure(connection).get_current_revision() == PREVIOUS_REVISION
