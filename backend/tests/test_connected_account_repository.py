from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.models import ConnectedAccount, User
from app.repositories.connected_account import ConnectedAccountRepository


@pytest.fixture
def repository(connected_account_session):
    return ConnectedAccountRepository(connected_account_session)


@pytest.fixture
def owners(connected_account_session):
    first_user = User(email="first-user@example.com")
    second_user = User(email="second-user@example.com")

    connected_account_session.add_all([first_user, second_user])
    connected_account_session.flush()

    user_ids = first_user.id, second_user.id

    connected_account_session.commit()

    return user_ids


def create_account(repository, user_id, subject, email):
    return repository.create(
        user_id=user_id,
        provider="google",
        provider_subject=subject,
        email=email,
    )


def test_repository_creates_account_without_committing(
    repository,
    connected_account_session,
    owners,
):
    owner_id, _ = owners

    account = create_account(
        repository,
        owner_id,
        "new-account",
        "candidate@example.com",
    )

    account_id = account.id

    assert isinstance(account_id, UUID)
    assert account.user_id == owner_id
    assert account.provider == "google"
    assert account.provider_subject == "new-account"
    assert account.email == "candidate@example.com"

    connected_account_session.expunge_all()

    assert (
        connected_account_session.get(
            ConnectedAccount,
            account_id,
        )
        is not None
    )

    connected_account_session.rollback()

    assert (
        connected_account_session.get(
            ConnectedAccount,
            account_id,
        )
        is None
    )

    assert connected_account_session.get(User, owner_id) is not None


def test_repository_retrieves_account_for_owner(repository, owners):
    owner_id, _ = owners

    account = create_account(
        repository,
        owner_id,
        "owned-account",
        "candidate@example.com",
    )

    result = repository.get_by_id(
        user_id=owner_id,
        account_id=account.id,
    )

    assert result is not None
    assert result.id == account.id
    assert result.user_id == owner_id


def test_repository_does_not_retrieve_another_users_account(
    repository,
    owners,
):
    owner_id, another_user_id = owners

    account = create_account(
        repository,
        owner_id,
        "private-account",
        "candidate@example.com",
    )

    assert (
        repository.get_by_id(
            user_id=another_user_id,
            account_id=account.id,
        )
        is None
    )

    assert (
        repository.get_by_id(
            user_id=owner_id,
            account_id=uuid4(),
        )
        is None
    )


def test_repository_lists_only_owned_accounts(repository, owners):
    owner_id, another_user_id = owners

    second = create_account(
        repository,
        owner_id,
        "second-account",
        "z@example.com",
    )

    first = create_account(
        repository,
        owner_id,
        "first-account",
        "a@example.com",
    )

    create_account(
        repository,
        another_user_id,
        "other-user-account",
        "other@example.com",
    )

    accounts = repository.list_by_user(user_id=owner_id)

    assert [account.id for account in accounts] == [
        first.id,
        second.id,
    ]

    assert all(account.user_id == owner_id for account in accounts)


def test_repository_returns_empty_list_for_user_without_accounts(
    repository,
    owners,
):
    owner_id, _ = owners

    assert repository.list_by_user(user_id=owner_id) == []


def test_repository_retrieves_verified_provider_identity(
    repository,
    owners,
):
    owner_id, another_user_id = owners

    account = create_account(
        repository,
        owner_id,
        "verified-subject",
        "shared@example.com",
    )

    create_account(
        repository,
        another_user_id,
        "different-subject",
        "shared@example.com",
    )

    result = repository.get_by_provider_identity(
        provider="google",
        provider_subject="verified-subject",
    )

    assert result is not None
    assert result.id == account.id
    assert result.user_id == owner_id

    assert (
        repository.get_by_provider_identity(
            provider="google",
            provider_subject="missing-subject",
        )
        is None
    )

    assert (
        repository.get_by_provider_identity(
            provider="microsoft",
            provider_subject="verified-subject",
        )
        is None
    )


def test_repository_updates_owned_account_without_committing(
    repository,
    connected_account_session,
    owners,
):
    owner_id, _ = owners

    account = create_account(
        repository,
        owner_id,
        "update-account",
        "original@example.com",
    )

    account_id = account.id

    connected_account_session.commit()

    updated_account = repository.update_email(
        user_id=owner_id,
        account_id=account_id,
        email="updated@example.com",
    )

    assert updated_account is not None
    assert updated_account.email == "updated@example.com"
    assert updated_account.provider_subject == "update-account"

    connected_account_session.expunge_all()

    stored_account = connected_account_session.get(
        ConnectedAccount,
        account_id,
    )

    assert stored_account.email == "updated@example.com"

    connected_account_session.rollback()
    connected_account_session.expunge_all()

    stored_account = connected_account_session.get(
        ConnectedAccount,
        account_id,
    )

    assert stored_account.email == "original@example.com"


def test_repository_cannot_update_another_users_account(
    repository,
    connected_account_session,
    owners,
):
    owner_id, another_user_id = owners

    account = create_account(
        repository,
        owner_id,
        "protected-account",
        "original@example.com",
    )

    account_id = account.id

    assert (
        repository.update_email(
            user_id=another_user_id,
            account_id=account_id,
            email="unauthorized@example.com",
        )
        is None
    )

    assert (
        repository.update_email(
            user_id=owner_id,
            account_id=uuid4(),
            email="missing@example.com",
        )
        is None
    )

    connected_account_session.expunge_all()

    stored_account = connected_account_session.get(
        ConnectedAccount,
        account_id,
    )

    assert stored_account.email == "original@example.com"


def test_repository_deletes_owned_account_without_committing(
    repository,
    connected_account_session,
    owners,
):
    owner_id, _ = owners

    account = create_account(
        repository,
        owner_id,
        "delete-account",
        "candidate@example.com",
    )

    account_id = account.id

    connected_account_session.commit()

    assert (
        repository.delete(
            user_id=owner_id,
            account_id=account_id,
        )
        is True
    )

    assert (
        connected_account_session.get(
            ConnectedAccount,
            account_id,
        )
        is None
    )

    connected_account_session.rollback()

    assert (
        connected_account_session.get(
            ConnectedAccount,
            account_id,
        )
        is not None
    )


def test_repository_cannot_delete_another_users_account(
    repository,
    connected_account_session,
    owners,
):
    owner_id, another_user_id = owners

    account = create_account(
        repository,
        owner_id,
        "protected-account",
        "candidate@example.com",
    )

    account_id = account.id

    assert (
        repository.delete(
            user_id=another_user_id,
            account_id=account_id,
        )
        is False
    )

    assert (
        repository.delete(
            user_id=owner_id,
            account_id=uuid4(),
        )
        is False
    )

    connected_account_session.expunge_all()

    assert (
        connected_account_session.get(
            ConnectedAccount,
            account_id,
        )
        is not None
    )


def test_repository_propagates_duplicate_identity_error(
    repository,
    connected_account_session,
    owners,
):
    owner_id, another_user_id = owners

    create_account(
        repository,
        owner_id,
        "duplicate-subject",
        "first@example.com",
    )

    with pytest.raises(IntegrityError) as exc:
        create_account(
            repository,
            another_user_id,
            "duplicate-subject",
            "second@example.com",
        )

    assert exc.value.orig.sqlstate == "23505"

    connected_account_session.rollback()

    assert (
        repository.get_by_provider_identity(
            provider="google",
            provider_subject="duplicate-subject",
        )
        is None
    )
