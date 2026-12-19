from sqlalchemy import (
    CheckConstraint,
    DateTime,
    String,
    UniqueConstraint,
    Uuid,
)

from app.db.base import Base
from app.models.connected_account import ConnectedAccount


def test_connected_account_uses_shared_declarative_base():
    assert issubclass(ConnectedAccount, Base)
    assert ConnectedAccount.__tablename__ == "connected_accounts"

    assert Base.metadata.tables["connected_accounts"] is ConnectedAccount.__table__


def test_connected_account_has_uuid_primary_key():
    column = ConnectedAccount.__table__.c.id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.primary_key is True
    assert column.nullable is False
    assert column.default is not None


def test_connected_account_requires_indexed_user_reference():
    table = ConnectedAccount.__table__
    column = table.c.user_id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.nullable is False

    foreign_keys = list(column.foreign_keys)

    assert len(foreign_keys) == 1
    assert foreign_keys[0].target_fullname == "users.id"
    assert foreign_keys[0].ondelete == "CASCADE"

    assert any(
        list(index.columns.keys()) == ["user_id"] and not index.unique for index in table.indexes
    )


def test_connected_account_requires_unique_provider_identity():
    table = ConnectedAccount.__table__

    provider = table.c.provider
    subject = table.c.provider_subject

    assert isinstance(provider.type, String)
    assert provider.type.length == 32
    assert provider.nullable is False

    assert isinstance(subject.type, String)
    assert subject.type.length == 255
    assert subject.nullable is False

    unique_constraints = [
        constraint for constraint in table.constraints if isinstance(constraint, UniqueConstraint)
    ]

    assert any(
        list(constraint.columns.keys()) == ["provider", "provider_subject"]
        for constraint in unique_constraints
    )


def test_connected_account_supports_only_google_provider():
    constraints = [
        constraint
        for constraint in ConnectedAccount.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    ]

    assert any(str(constraint.sqltext) == "provider IN ('google')" for constraint in constraints)


def test_connected_account_requires_email_without_using_it_as_identity():
    table = ConnectedAccount.__table__
    column = table.c.email

    assert isinstance(column.type, String)
    assert column.type.length == 254
    assert column.nullable is False

    assert not any(
        "email" in constraint.columns.keys()
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
    )


def test_connected_account_has_timezone_aware_timestamps():
    table = ConnectedAccount.__table__

    for column_name in ("created_at", "updated_at"):
        column = table.c[column_name]

        assert isinstance(column.type, DateTime)
        assert column.type.timezone is True
        assert column.nullable is False
        assert column.server_default is not None

    assert table.c.updated_at.onupdate is not None
