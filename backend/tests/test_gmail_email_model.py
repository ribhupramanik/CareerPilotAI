from sqlalchemy import (
    CheckConstraint,
    DateTime,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)

from app.db.base import Base
from app.models import GmailEmail
from app.models.gmail_email import GmailEmail as GmailEmailModel


def test_gmail_email_uses_shared_declarative_base():
    assert GmailEmail is GmailEmailModel
    assert issubclass(GmailEmail, Base)

    assert GmailEmail.__tablename__ == "gmail_emails"

    assert Base.metadata.tables["gmail_emails"] is (GmailEmail.__table__)


def test_gmail_email_has_uuid_primary_key():
    column = GmailEmail.__table__.c.id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.primary_key is True
    assert column.nullable is False
    assert column.default is not None


def test_gmail_email_references_connected_account():
    column = GmailEmail.__table__.c.connected_account_id

    assert isinstance(column.type, Uuid)
    assert column.type.as_uuid is True
    assert column.nullable is False

    foreign_keys = list(column.foreign_keys)

    assert len(foreign_keys) == 1

    assert foreign_keys[0].target_fullname == ("connected_accounts.id")

    assert foreign_keys[0].ondelete == "CASCADE"


def test_gmail_email_defines_provider_identifiers():
    table = GmailEmail.__table__

    for name in (
        "gmail_message_id",
        "gmail_thread_id",
    ):
        column = table.c[name]

        assert isinstance(column.type, String)
        assert column.type.length == 255
        assert column.nullable is False


def test_gmail_email_prevents_duplicate_messages_per_account():
    constraints = [
        constraint
        for constraint in GmailEmail.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    ]

    matching_constraints = [
        constraint
        for constraint in constraints
        if list(constraint.columns.keys())
        == [
            "connected_account_id",
            "gmail_message_id",
        ]
    ]

    assert len(matching_constraints) == 1

    assert matching_constraints[0].name == ("uq_gmail_emails_account_message")

    assert GmailEmail.__table__.c.gmail_message_id.unique is not True


def test_gmail_email_stores_encrypted_content():
    table = GmailEmail.__table__

    column = table.c.encrypted_content

    assert isinstance(column.type, Text)
    assert column.nullable is False

    for name in (
        "subject",
        "sender",
        "body_text",
        "snippet",
        "label_ids",
        "payload",
        "raw_message",
    ):
        assert name not in table.c


def test_gmail_email_enforces_nonempty_required_values():
    constraints = {
        str(constraint.sqltext)
        for constraint in GmailEmail.__table__.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert "length(gmail_message_id) > 0" in constraints
    assert "length(gmail_thread_id) > 0" in constraints
    assert "length(encrypted_content) > 0" in constraints


def test_gmail_email_has_timezone_aware_timestamps():
    table = GmailEmail.__table__

    for name in (
        "received_at",
        "created_at",
        "updated_at",
    ):
        column = table.c[name]

        assert isinstance(column.type, DateTime)
        assert column.type.timezone is True
        assert column.nullable is False

    assert table.c.created_at.server_default is not None
    assert table.c.updated_at.server_default is not None
    assert table.c.updated_at.onupdate is not None


def test_gmail_email_defines_account_scoped_indexes():
    indexes = {index.name: list(index.columns.keys()) for index in GmailEmail.__table__.indexes}

    assert indexes["ix_gmail_emails_account_received_at"] == [
        "connected_account_id",
        "received_at",
    ]

    assert indexes["ix_gmail_emails_account_thread"] == [
        "connected_account_id",
        "gmail_thread_id",
    ]
