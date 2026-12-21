import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import delete, insert, inspect, select
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.db.migrations import create_alembic_config
from app.models.auth_session import AuthSession
from app.models.user import User


def create_digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def create_user(session, email="candidate@example.com"):
    user = User(email=email)

    session.add(user)
    session.flush()

    return user


def create_auth_session(
    session,
    user_id,
    *,
    value="test-session-token",
):
    auth_session = AuthSession(
        token_digest=create_digest(value),
        user_id=user_id,
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )

    session.add(auth_session)
    session.flush()

    return auth_session


def test_auth_session_model_defines_expected_schema():
    table = AuthSession.__table__

    assert table.name == "auth_sessions"

    assert set(table.columns.keys()) == {
        "token_digest",
        "user_id",
        "expires_at",
        "created_at",
    }

    assert table.c.token_digest.primary_key is True
    assert table.c.token_digest.type.length == 64
    assert table.c.expires_at.type.timezone is True
    assert table.c.created_at.type.timezone is True

    assert all(not column.nullable for column in table.columns)

    foreign_key = next(iter(table.c.user_id.foreign_keys))

    assert foreign_key.target_fullname == "users.id"
    assert foreign_key.ondelete == "CASCADE"

    assert {index.name for index in table.indexes} == {
        "ix_auth_sessions_user_id",
        "ix_auth_sessions_expires_at",
    }


def test_auth_session_can_be_persisted_and_retrieved(
    auth_session_db,
):
    user = create_user(auth_session_db)

    auth_session = create_auth_session(
        auth_session_db,
        user.id,
    )

    token_digest = auth_session.token_digest

    auth_session_db.expire_all()

    persisted = auth_session_db.get(
        AuthSession,
        token_digest,
    )

    assert persisted is not None
    assert persisted.token_digest == create_digest("test-session-token")

    assert persisted.user_id == user.id
    assert persisted.created_at is not None
    assert persisted.created_at.tzinfo is not None
    assert persisted.expires_at.tzinfo is not None

    assert persisted.expires_at > persisted.created_at


def test_user_can_have_multiple_auth_sessions(
    auth_session_db,
):
    user = create_user(auth_session_db)

    first = create_auth_session(
        auth_session_db,
        user.id,
        value="first-session-token",
    )

    second = create_auth_session(
        auth_session_db,
        user.id,
        value="second-session-token",
    )

    sessions = auth_session_db.scalars(
        select(AuthSession).where(AuthSession.user_id == user.id)
    ).all()

    assert len(sessions) == 2

    assert first.token_digest != second.token_digest


@pytest.mark.parametrize(
    "invalid_digest",
    [
        "a" * 63,
        "g" * 64,
        "A" * 64,
    ],
)
def test_database_rejects_invalid_session_digest(
    auth_session_db,
    invalid_digest,
):
    user = create_user(auth_session_db)

    with pytest.raises(IntegrityError) as error:
        auth_session_db.execute(
            insert(AuthSession).values(
                token_digest=invalid_digest,
                user_id=user.id,
                expires_at=(datetime.now(UTC) + timedelta(hours=24)),
            )
        )

    assert error.value.orig.diag.constraint_name == "ck_auth_sessions_token_digest_format"


def test_database_rejects_duplicate_session_digest(
    auth_session_db,
):
    user = create_user(auth_session_db)

    auth_session = create_auth_session(
        auth_session_db,
        user.id,
    )

    with pytest.raises(IntegrityError) as error:
        auth_session_db.execute(
            insert(AuthSession).values(
                token_digest=auth_session.token_digest,
                user_id=user.id,
                expires_at=auth_session.expires_at,
            )
        )

    assert error.value.orig.diag.constraint_name == "pk_auth_sessions"


def test_database_rejects_session_for_nonexistent_user(
    auth_session_db,
):
    with pytest.raises(IntegrityError) as error:
        auth_session_db.execute(
            insert(AuthSession).values(
                token_digest=create_digest("invalid-owner-session"),
                user_id=uuid4(),
                expires_at=(datetime.now(UTC) + timedelta(hours=24)),
            )
        )

    assert error.value.orig.diag.constraint_name == "fk_auth_sessions_user_id_users"


def test_deleting_user_removes_only_their_auth_sessions(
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

    create_auth_session(
        auth_session_db,
        first_user.id,
        value="first-user-session-one",
    )

    create_auth_session(
        auth_session_db,
        first_user.id,
        value="first-user-session-two",
    )

    remaining_session = create_auth_session(
        auth_session_db,
        second_user.id,
        value="second-user-session",
    )

    remaining_digest = remaining_session.token_digest

    auth_session_db.execute(delete(User).where(User.id == first_user.id))

    auth_session_db.flush()

    session_digests = auth_session_db.scalars(select(AuthSession.token_digest)).all()

    assert session_digests == [remaining_digest]


def test_auth_session_migration_can_be_downgraded(
    auth_session_connection,
):
    inspector = inspect(auth_session_connection)

    assert inspector.has_table("auth_sessions")

    config = create_alembic_config()

    config.attributes["connection"] = auth_session_connection

    command.downgrade(
        config,
        "0006_create_login_identities",
    )

    inspector = inspect(auth_session_connection)

    assert not inspector.has_table("auth_sessions")
    assert inspector.has_table("users")
    assert inspector.has_table("login_identities")
    assert inspector.has_table("oauth_transactions")
    assert inspector.has_table("oauth_credentials")
