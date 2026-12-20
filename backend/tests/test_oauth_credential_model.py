from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import ARRAY

from app.db.base import Base
from app.models.oauth_credential import OAuthCredential


def test_oauth_credential_uses_shared_declarative_base():
    assert issubclass(OAuthCredential, Base)
    assert OAuthCredential.__tablename__ == "oauth_credentials"

    assert Base.metadata.tables["oauth_credentials"] is OAuthCredential.__table__


def test_oauth_credential_has_uuid_primary_key():
    column = OAuthCredential.__table__.c.id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.primary_key is True
    assert column.nullable is False
    assert column.default is not None


def test_oauth_credential_requires_unique_connected_account():
    table = OAuthCredential.__table__
    column = table.c.connected_account_id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.nullable is False

    foreign_keys = list(column.foreign_keys)

    assert len(foreign_keys) == 1
    assert foreign_keys[0].target_fullname == "connected_accounts.id"
    assert foreign_keys[0].ondelete == "CASCADE"

    assert any(
        list(constraint.columns.keys()) == ["connected_account_id"]
        for constraint in table.constraints
        if isinstance(constraint, UniqueConstraint)
    )


def test_oauth_credential_defines_encrypted_token_columns():
    table = OAuthCredential.__table__

    access_token = table.c.encrypted_access_token
    refresh_token = table.c.encrypted_refresh_token

    assert isinstance(access_token.type, Text)
    assert access_token.nullable is False

    assert isinstance(refresh_token.type, Text)
    assert refresh_token.nullable is True

    assert "access_token" not in table.c
    assert "refresh_token" not in table.c


def test_oauth_credential_defines_token_integrity_constraints():
    constraints = {
        str(constraint.sqltext)
        for constraint in OAuthCredential.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert "length(encrypted_access_token) > 0" in constraints

    assert ("encrypted_refresh_token IS NULL OR length(encrypted_refresh_token) > 0") in constraints

    assert (
        "refresh_token_expires_at IS NULL OR encrypted_refresh_token IS NOT NULL"
    ) in constraints


def test_oauth_credential_has_timezone_aware_expiry_fields():
    table = OAuthCredential.__table__

    access_expiry = table.c.expires_at
    refresh_expiry = table.c.refresh_token_expires_at

    assert isinstance(access_expiry.type, DateTime)
    assert access_expiry.type.timezone is True
    assert access_expiry.nullable is False

    assert isinstance(refresh_expiry.type, DateTime)
    assert refresh_expiry.type.timezone is True
    assert refresh_expiry.nullable is True


def test_oauth_credential_stores_granted_scopes_as_array():
    column = OAuthCredential.__table__.c.granted_scopes

    assert isinstance(column.type, ARRAY)
    assert isinstance(column.type.item_type, Text)
    assert column.nullable is False


def test_oauth_credential_has_timezone_aware_timestamps():
    table = OAuthCredential.__table__

    for column_name in ("created_at", "updated_at"):
        column = table.c[column_name]

        assert isinstance(column.type, DateTime)
        assert column.type.timezone is True
        assert column.nullable is False
        assert column.server_default is not None

    assert table.c.updated_at.onupdate is not None
