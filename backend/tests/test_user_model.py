from sqlalchemy import DateTime, String, UniqueConstraint, Uuid

from app.db.base import Base
from app.models.user import User


def test_user_model_uses_shared_declarative_base():
    assert issubclass(User, Base)
    assert User.__tablename__ == "users"
    assert Base.metadata.tables["users"] is User.__table__


def test_user_model_has_uuid_primary_key():
    column = User.__table__.c.id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.primary_key is True
    assert column.nullable is False
    assert column.default is not None


def test_user_model_requires_unique_email():
    table = User.__table__
    column = table.c.email

    assert isinstance(column.type, String)
    assert column.type.length == 254
    assert column.nullable is False

    unique_constraints = [
        constraint for constraint in table.constraints if isinstance(constraint, UniqueConstraint)
    ]

    assert any(list(constraint.columns.keys()) == ["email"] for constraint in unique_constraints)


def test_user_model_allows_optional_display_name():
    column = User.__table__.c.display_name

    assert isinstance(column.type, String)
    assert column.type.length == 100
    assert column.nullable is True


def test_user_model_has_timezone_aware_timestamps():
    table = User.__table__

    for column_name in ("created_at", "updated_at"):
        column = table.c[column_name]

        assert isinstance(column.type, DateTime)
        assert column.type.timezone is True
        assert column.nullable is False
        assert column.server_default is not None

    assert table.c.updated_at.onupdate is not None
