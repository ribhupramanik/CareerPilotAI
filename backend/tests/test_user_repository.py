from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.models import User
from app.repositories.user import UserRepository


@pytest.fixture
def repository(db_session):
    return UserRepository(db_session)


def test_repository_creates_user_without_committing(
    repository,
    db_session,
):
    user = repository.create(
        email="candidate@example.com",
        display_name="Demo Candidate",
    )

    assert isinstance(user.id, UUID)
    assert user.email == "candidate@example.com"
    assert user.display_name == "Demo Candidate"

    user_id = user.id

    db_session.expunge_all()

    stored_user = db_session.get(User, user_id)

    assert stored_user is not None
    assert stored_user.email == "candidate@example.com"

    db_session.rollback()

    assert db_session.get(User, user_id) is None


def test_repository_creates_user_without_display_name(repository):
    user = repository.create(email="anonymous@example.com")

    assert user.display_name is None


def test_repository_retrieves_user_by_id(repository):
    user = repository.create(email="candidate@example.com")

    result = repository.get_by_id(user.id)

    assert result is not None
    assert result.id == user.id
    assert result.email == user.email


def test_repository_retrieves_user_by_email(repository):
    user = repository.create(email="candidate@example.com")

    result = repository.get_by_email("candidate@example.com")

    assert result is not None
    assert result.id == user.id


def test_repository_returns_none_for_missing_user(repository):
    assert repository.get_by_id(uuid4()) is None
    assert repository.get_by_email("missing@example.com") is None


@pytest.mark.parametrize(
    "display_name",
    ["Updated Candidate", None],
)
def test_repository_updates_user_display_name(
    repository,
    db_session,
    display_name,
):
    user = repository.create(
        email="candidate@example.com",
        display_name="Original Name",
    )

    user_id = user.id

    updated_user = repository.update_display_name(
        user_id,
        display_name,
    )

    assert updated_user is not None
    assert updated_user.display_name == display_name

    db_session.expunge_all()

    stored_user = db_session.get(User, user_id)

    assert stored_user is not None
    assert stored_user.display_name == display_name
    assert stored_user.email == "candidate@example.com"


def test_repository_cannot_update_missing_user(repository):
    result = repository.update_display_name(
        uuid4(),
        "Missing Candidate",
    )

    assert result is None


def test_repository_propagates_duplicate_email_error(
    repository,
    db_session,
):
    repository.create(email="duplicate@example.com")

    with pytest.raises(IntegrityError) as exc:
        repository.create(email="duplicate@example.com")

    assert exc.value.orig.sqlstate == "23505"

    db_session.rollback()

    assert repository.get_by_email("duplicate@example.com") is None
