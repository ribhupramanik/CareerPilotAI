from sqlalchemy import CheckConstraint, DateTime, String, Text, Uuid

from app.db.base import Base
from app.models.oauth_transaction import OAuthTransaction


def test_oauth_transaction_uses_shared_declarative_base():
    assert issubclass(OAuthTransaction, Base)
    assert OAuthTransaction.__tablename__ == "oauth_transactions"
    assert "oauth_transactions" in Base.metadata.tables


def test_oauth_transaction_uses_state_digest_as_primary_key():
    table = OAuthTransaction.__table__
    column = table.c.state_digest

    assert isinstance(column.type, String)
    assert column.type.length == 64
    assert column.primary_key is True
    assert column.nullable is False

    assert list(table.primary_key.columns.keys()) == ["state_digest"]


def test_oauth_transaction_stores_browser_and_nonce_digests():
    table = OAuthTransaction.__table__

    for name in ("browser_session_digest", "nonce_digest"):
        column = table.c[name]

        assert isinstance(column.type, String)
        assert column.type.length == 64
        assert column.nullable is False


def test_oauth_transaction_stores_encrypted_code_verifier():
    table = OAuthTransaction.__table__
    column = table.c.encrypted_code_verifier

    assert isinstance(column.type, Text)
    assert column.nullable is False

    for name in (
        "state",
        "nonce",
        "code_verifier",
        "browser_session_id",
    ):
        assert name not in table.c


def test_oauth_transaction_has_required_authorization_purpose():
    column = OAuthTransaction.__table__.c.purpose

    assert isinstance(column.type, String)
    assert column.type.length == 32
    assert column.nullable is False


def test_oauth_transaction_has_optional_initiating_user():
    column = OAuthTransaction.__table__.c.initiating_user_id

    assert isinstance(column.type, Uuid)
    assert column.nullable is True
    assert column.index is True

    foreign_key = next(iter(column.foreign_keys))

    assert foreign_key.target_fullname == "users.id"
    assert foreign_key.ondelete == "CASCADE"


def test_oauth_transaction_has_timezone_aware_timestamps():
    table = OAuthTransaction.__table__

    expires_at = table.c.expires_at
    created_at = table.c.created_at

    assert isinstance(expires_at.type, DateTime)
    assert expires_at.type.timezone is True
    assert expires_at.nullable is False
    assert expires_at.index is True

    assert isinstance(created_at.type, DateTime)
    assert created_at.type.timezone is True
    assert created_at.nullable is False
    assert created_at.server_default is not None


def test_oauth_transaction_has_required_check_constraints():
    constraints = {
        constraint.name
        for constraint in OAuthTransaction.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert constraints == {
        "ck_oauth_transactions_purpose_supported",
        "ck_oauth_transactions_purpose_user_binding",
        "ck_oauth_transactions_digest_length",
        "ck_oauth_transactions_verifier_not_empty",
    }
