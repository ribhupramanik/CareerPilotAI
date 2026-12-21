import base64
import hashlib
import re
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.models.auth_session import AuthSession
from app.models.user import User
from app.repositories.auth_session import AuthSessionRepository


def create_user(session, email="candidate@example.com"):
    user = User(email=email)

    session.add(user)
    session.flush()

    return user


def digest_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def get_raw_token(issued):
    return issued.token.get_secret_value()


def set_session_expiry(session, issued, expires_at):
    token_digest = digest_token(get_raw_token(issued))

    record = session.get(
        AuthSession,
        token_digest,
    )

    assert record is not None

    record.expires_at = expires_at

    session.flush()


def get_stored_digests(session):
    return set(session.scalars(select(AuthSession.token_digest)).all())


def test_repository_creates_secure_auth_session(
    auth_session_db,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    before = datetime.now(UTC)

    issued = repository.create(
        user_id=user.id,
    )

    after = datetime.now(UTC)

    assert isinstance(issued.token, SecretStr)
    assert issued.user_id == user.id

    raw_token = get_raw_token(issued)

    assert re.fullmatch(
        r"[A-Za-z0-9_-]{43}",
        raw_token,
    )

    assert len(base64.urlsafe_b64decode(raw_token + "=")) == 32

    assert raw_token not in repr(issued)

    assert before + timedelta(hours=24) <= issued.expires_at <= after + timedelta(hours=24)

    record = auth_session_db.get(
        AuthSession,
        digest_token(raw_token),
    )

    assert record is not None
    assert record.user_id == user.id
    assert record.expires_at == issued.expires_at
    assert record.token_digest != raw_token


def test_repository_issues_unique_sessions_and_resolves_owners(
    auth_session_db,
):
    first_user = create_user(
        auth_session_db,
        email="first@example.com",
    )

    second_user = create_user(
        auth_session_db,
        email="second@example.com",
    )

    repository = AuthSessionRepository(auth_session_db)

    first = repository.create(
        user_id=first_user.id,
    )

    second = repository.create(
        user_id=first_user.id,
    )

    third = repository.create(
        user_id=second_user.id,
    )

    tokens = {
        get_raw_token(first),
        get_raw_token(second),
        get_raw_token(third),
    }

    assert len(tokens) == 3

    assert (
        repository.get_user_id(
            token=get_raw_token(first),
        )
        == first_user.id
    )

    assert (
        repository.get_user_id(
            token=get_raw_token(second),
        )
        == first_user.id
    )

    assert (
        repository.get_user_id(
            token=get_raw_token(third),
        )
        == second_user.id
    )


@pytest.mark.parametrize(
    "invalid_token",
    [
        None,
        "",
        "invalid-token",
        "a" * 42,
        "a" * 44,
        "!" * 43,
        "a" * 43,
    ],
)
def test_repository_rejects_invalid_session_tokens(
    auth_session_db,
    invalid_token,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    issued = repository.create(
        user_id=user.id,
    )

    assert (
        repository.get_user_id(
            token=invalid_token,
        )
        is None
    )

    assert (
        repository.revoke(
            token=invalid_token,
        )
        is False
    )

    assert (
        repository.get_user_id(
            token=get_raw_token(issued),
        )
        == user.id
    )


def test_repository_rejects_expired_session(
    auth_session_db,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    issued = repository.create(
        user_id=user.id,
    )

    set_session_expiry(
        auth_session_db,
        issued,
        datetime.now(UTC) - timedelta(seconds=1),
    )

    assert (
        repository.get_user_id(
            token=get_raw_token(issued),
        )
        is None
    )


def test_repository_revokes_only_requested_session(
    auth_session_db,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    first = repository.create(
        user_id=user.id,
    )

    second = repository.create(
        user_id=user.id,
    )

    first_token = get_raw_token(first)
    second_token = get_raw_token(second)

    assert (
        repository.revoke(
            token=first_token,
        )
        is True
    )

    assert (
        repository.get_user_id(
            token=first_token,
        )
        is None
    )

    assert (
        repository.get_user_id(
            token=second_token,
        )
        == user.id
    )

    assert (
        repository.revoke(
            token=first_token,
        )
        is False
    )


def test_repository_rejects_session_for_nonexistent_user(
    auth_session_db,
):
    repository = AuthSessionRepository(auth_session_db)

    with pytest.raises(IntegrityError):
        repository.create(
            user_id=uuid4(),
        )


def test_repository_does_not_commit_session_creation(
    auth_session_db,
):
    user = create_user(auth_session_db)

    auth_session_db.commit()

    repository = AuthSessionRepository(auth_session_db)

    issued = repository.create(
        user_id=user.id,
    )

    token_digest = digest_token(get_raw_token(issued))

    assert token_digest in get_stored_digests(auth_session_db)

    auth_session_db.rollback()

    assert token_digest not in get_stored_digests(auth_session_db)


def test_repository_does_not_commit_session_revocation(
    auth_session_db,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    issued = repository.create(
        user_id=user.id,
    )

    token = get_raw_token(issued)

    auth_session_db.commit()

    assert repository.revoke(token=token) is True

    assert (
        repository.get_user_id(
            token=token,
        )
        is None
    )

    auth_session_db.rollback()

    assert (
        repository.get_user_id(
            token=token,
        )
        == user.id
    )


def test_repository_deletes_expired_sessions_in_bounded_batches(
    auth_session_db,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    oldest = repository.create(
        user_id=user.id,
    )

    older = repository.create(
        user_id=user.id,
    )

    expired = repository.create(
        user_id=user.id,
    )

    active = repository.create(
        user_id=user.id,
    )

    now = datetime.now(UTC)

    for issued, minutes in (
        (oldest, 30),
        (older, 20),
        (expired, 10),
    ):
        set_session_expiry(
            auth_session_db,
            issued,
            now - timedelta(minutes=minutes),
        )

    assert (
        repository.delete_expired(
            limit=2,
        )
        == 2
    )

    assert get_stored_digests(auth_session_db) == {
        digest_token(get_raw_token(expired)),
        digest_token(get_raw_token(active)),
    }

    assert (
        repository.delete_expired(
            limit=2,
        )
        == 1
    )

    assert get_stored_digests(auth_session_db) == {
        digest_token(get_raw_token(active)),
    }

    assert (
        repository.delete_expired(
            limit=2,
        )
        == 0
    )

    assert (
        repository.get_user_id(
            token=get_raw_token(active),
        )
        == user.id
    )


@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, 1001, True, 1.5],
)
def test_repository_rejects_invalid_cleanup_batch_size(
    auth_session_db,
    invalid_limit,
):
    repository = AuthSessionRepository(auth_session_db)

    with pytest.raises(ValueError):
        repository.delete_expired(
            limit=invalid_limit,
        )


def test_repository_does_not_commit_expired_session_cleanup(
    auth_session_db,
):
    user = create_user(auth_session_db)

    repository = AuthSessionRepository(auth_session_db)

    issued = repository.create(
        user_id=user.id,
    )

    token_digest = digest_token(get_raw_token(issued))

    set_session_expiry(
        auth_session_db,
        issued,
        datetime.now(UTC) - timedelta(minutes=1),
    )

    auth_session_db.commit()

    assert repository.delete_expired() == 1

    assert token_digest not in get_stored_digests(auth_session_db)

    auth_session_db.rollback()

    assert token_digest in get_stored_digests(auth_session_db)
