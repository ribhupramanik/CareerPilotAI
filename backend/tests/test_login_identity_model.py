from sqlalchemy import DateTime, Uuid

from app.db.base import Base
from app.models.login_identity import LoginIdentity


def test_login_identity_uses_shared_declarative_base():
    assert issubclass(LoginIdentity, Base)
    assert LoginIdentity.__tablename__ == "login_identities"
    assert "login_identities" in Base.metadata.tables


def test_login_identity_uses_connected_account_as_primary_key():
    table = LoginIdentity.__table__
    column = table.c.connected_account_id

    assert isinstance(column.type, Uuid)
    assert column.primary_key is True
    assert column.nullable is False

    assert list(table.primary_key.columns.keys()) == ["connected_account_id"]


def test_login_identity_references_connected_account():
    column = LoginIdentity.__table__.c.connected_account_id

    assert len(column.foreign_keys) == 1

    foreign_key = next(iter(column.foreign_keys))

    assert foreign_key.target_fullname == "connected_accounts.id"
    assert foreign_key.ondelete == "CASCADE"


def test_login_identity_has_timezone_aware_creation_timestamp():
    column = LoginIdentity.__table__.c.created_at

    assert isinstance(column.type, DateTime)
    assert column.type.timezone is True
    assert column.nullable is False
    assert column.server_default is not None


def test_login_identity_does_not_duplicate_account_information():
    table = LoginIdentity.__table__

    assert set(table.c.keys()) == {
        "connected_account_id",
        "created_at",
    }
