from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from alembic.migration import MigrationContext
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.db.migrations import create_alembic_config
from app.models import ConnectedAccount, User

PREVIOUS_REVISION = "0002_create_users"


@pytest.fixture
def account_owner(connected_account_session):
    user = User(email="candidate@example.com")

    connected_account_session.add(user)
    connected_account_session.flush()

    return user


def test_connected_account_can_be_persisted_and_retrieved(
    connected_account_session,
    account_owner,
):
    account = ConnectedAccount(
        user_id=account_owner.id,
        provider="google",
        provider_subject="google-subject-001",
        email="candidate@example.com",
    )

    owner_id = account_owner.id

    connected_account_session.add(account)
    connected_account_session.commit()

    account_id = account.id

    connected_account_session.expunge_all()

    stored_account = connected_account_session.get(
        ConnectedAccount,
        account_id,
    )

    assert stored_account is not None
    assert isinstance(stored_account.id, UUID)
    assert stored_account.id.version == 4
    assert stored_account.user_id == owner_id
    assert stored_account.provider == "google"
    assert stored_account.provider_subject == "google-subject-001"
    assert stored_account.email == "candidate@example.com"
    assert stored_account.created_at.utcoffset() is not None
    assert stored_account.updated_at.utcoffset() is not None


def test_user_can_have_multiple_connected_accounts(
    connected_account_session,
    account_owner,
):
    accounts = [
        ConnectedAccount(
            user_id=account_owner.id,
            provider="google",
            provider_subject="personal-account",
            email="personal@example.com",
        ),
        ConnectedAccount(
            user_id=account_owner.id,
            provider="google",
            provider_subject="professional-account",
            email="professional@example.com",
        ),
    ]

    connected_account_session.add_all(accounts)
    connected_account_session.flush()

    statement = select(ConnectedAccount).where(ConnectedAccount.user_id == account_owner.id)

    stored_accounts = connected_account_session.scalars(statement).all()

    assert len(stored_accounts) == 2

    assert {account.provider_subject for account in stored_accounts} == {
        "personal-account",
        "professional-account",
    }


def test_distinct_provider_identities_can_share_email(
    connected_account_session,
    account_owner,
):
    another_user = User(email="another-candidate@example.com")

    connected_account_session.add(another_user)
    connected_account_session.flush()

    accounts = [
        ConnectedAccount(
            user_id=account_owner.id,
            provider="google",
            provider_subject="identity-one",
            email="shared@example.com",
        ),
        ConnectedAccount(
            user_id=another_user.id,
            provider="google",
            provider_subject="identity-two",
            email="shared@example.com",
        ),
    ]

    connected_account_session.add_all(accounts)
    connected_account_session.flush()

    statement = select(ConnectedAccount).where(ConnectedAccount.email == "shared@example.com")

    assert len(connected_account_session.scalars(statement).all()) == 2


def test_database_rejects_duplicate_provider_identity(
    connected_account_session,
    account_owner,
):
    another_user = User(email="another-candidate@example.com")

    connected_account_session.add(another_user)
    connected_account_session.flush()

    first_account = ConnectedAccount(
        user_id=account_owner.id,
        provider="google",
        provider_subject="duplicate-identity",
        email="first@example.com",
    )

    connected_account_session.add(first_account)
    connected_account_session.flush()

    duplicate_account = ConnectedAccount(
        user_id=another_user.id,
        provider="google",
        provider_subject="duplicate-identity",
        email="second@example.com",
    )

    connected_account_session.add(duplicate_account)

    with pytest.raises(IntegrityError) as exc:
        connected_account_session.flush()

    assert exc.value.orig.sqlstate == "23505"
    assert exc.value.orig.diag.constraint_name == "uq_connected_accounts_provider_subject"

    connected_account_session.rollback()


def test_database_rejects_nonexistent_account_owner(
    connected_account_session,
):
    account = ConnectedAccount(
        user_id=uuid4(),
        provider="google",
        provider_subject="orphan-account",
        email="orphan@example.com",
    )

    connected_account_session.add(account)

    with pytest.raises(IntegrityError) as exc:
        connected_account_session.flush()

    assert exc.value.orig.sqlstate == "23503"

    connected_account_session.rollback()


def test_database_rejects_unsupported_provider(
    connected_account_session,
    account_owner,
):
    account = ConnectedAccount(
        user_id=account_owner.id,
        provider="microsoft",
        provider_subject="unsupported-account",
        email="candidate@example.com",
    )

    connected_account_session.add(account)

    with pytest.raises(IntegrityError) as exc:
        connected_account_session.flush()

    assert exc.value.orig.sqlstate == "23514"

    connected_account_session.rollback()


def test_deleting_user_removes_only_their_connected_accounts(
    connected_account_session,
    account_owner,
):
    another_user = User(email="another-candidate@example.com")

    connected_account_session.add(another_user)
    connected_account_session.flush()

    accounts = [
        ConnectedAccount(
            user_id=account_owner.id,
            provider="google",
            provider_subject="first-owned-account",
            email="first@example.com",
        ),
        ConnectedAccount(
            user_id=account_owner.id,
            provider="google",
            provider_subject="second-owned-account",
            email="second@example.com",
        ),
        ConnectedAccount(
            user_id=another_user.id,
            provider="google",
            provider_subject="other-user-account",
            email="other@example.com",
        ),
    ]

    connected_account_session.add_all(accounts)
    connected_account_session.flush()

    other_user_id = another_user.id

    connected_account_session.delete(account_owner)
    connected_account_session.flush()
    connected_account_session.expunge_all()

    remaining_accounts = connected_account_session.scalars(select(ConnectedAccount)).all()

    assert len(remaining_accounts) == 1
    assert remaining_accounts[0].user_id == other_user_id
    assert remaining_accounts[0].provider_subject == "other-user-account"

    assert connected_account_session.get(User, other_user_id) is not None


def test_connected_account_update_refreshes_timestamp(
    connected_account_session,
    account_owner,
):
    previous_timestamp = datetime(2000, 1, 1, tzinfo=UTC)

    account = ConnectedAccount(
        user_id=account_owner.id,
        provider="google",
        provider_subject="update-account",
        email="original@example.com",
        updated_at=previous_timestamp,
    )

    connected_account_session.add(account)
    connected_account_session.flush()
    connected_account_session.refresh(account)

    original_created_at = account.created_at

    account.email = "updated@example.com"

    connected_account_session.flush()
    connected_account_session.refresh(account)

    assert account.email == "updated@example.com"
    assert account.updated_at > previous_timestamp
    assert account.created_at == original_created_at


def test_connected_account_migration_can_be_downgraded(
    connected_account_connection,
):
    assert inspect(connected_account_connection).has_table("connected_accounts")

    config = create_alembic_config()
    config.attributes["connection"] = connected_account_connection

    command.downgrade(config, PREVIOUS_REVISION)

    inspector = inspect(connected_account_connection)

    assert not inspector.has_table("connected_accounts")
    assert inspector.has_table("users")

    assert (
        MigrationContext.configure(connected_account_connection).get_current_revision()
        == PREVIOUS_REVISION
    )
