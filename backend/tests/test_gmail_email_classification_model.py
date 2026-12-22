from sqlalchemy import DateTime, String, Uuid

from app.db.base import Base
from app.models import GmailEmailClassification
from app.models.gmail_email_classification import (
    GmailEmailClassification as ClassificationModel,
)


def test_classification_model_is_registered():
    assert GmailEmailClassification is ClassificationModel

    assert Base.metadata.tables["gmail_email_classifications"] is ClassificationModel.__table__


def test_classification_model_has_required_columns():
    columns = ClassificationModel.__table__.columns

    assert set(columns.keys()) == {
        "gmail_email_id",
        "predicted_category",
        "model_name",
        "prompt_version",
        "prompt_sha256",
        "review_status",
        "classified_at",
        "reviewed_category",
        "reviewed_at",
    }

    assert isinstance(columns.gmail_email_id.type, Uuid)

    assert isinstance(
        columns.predicted_category.type,
        String,
    )

    assert columns.predicted_category.type.length == 32
    assert columns.model_name.type.length == 128
    assert columns.prompt_version.type.length == 32
    assert columns.prompt_sha256.type.length == 64
    assert columns.review_status.type.length == 16
    assert columns.reviewed_category.type.length == 32

    for name in (
        "gmail_email_id",
        "predicted_category",
        "model_name",
        "prompt_version",
        "prompt_sha256",
        "review_status",
        "classified_at",
    ):
        assert columns[name].nullable is False

    assert columns.reviewed_category.nullable is True
    assert columns.reviewed_at.nullable is True


def test_classification_has_one_to_one_email_relationship():
    table = ClassificationModel.__table__

    assert list(table.primary_key.columns.keys()) == ["gmail_email_id"]

    foreign_keys = list(table.columns.gmail_email_id.foreign_keys)

    assert len(foreign_keys) == 1

    foreign_key = foreign_keys[0]

    assert foreign_key.target_fullname == "gmail_emails.id"
    assert foreign_key.ondelete == "CASCADE"


def test_classification_has_required_defaults_and_constraints():
    table = ClassificationModel.__table__
    columns = table.columns

    assert columns.review_status.server_default is not None
    assert columns.classified_at.server_default is not None

    assert isinstance(columns.classified_at.type, DateTime)
    assert columns.classified_at.type.timezone is True

    assert isinstance(columns.reviewed_at.type, DateTime)
    assert columns.reviewed_at.type.timezone is True

    constraints = {constraint.name for constraint in table.constraints}

    assert {
        "ck_gmail_email_classifications_predicted_category_supported",
        "ck_gmail_email_classifications_reviewed_category_supported",
        "ck_gmail_email_classifications_review_status_supported",
        "ck_gmail_email_classifications_review_state_consistent",
        "ck_gmail_email_classifications_model_name_not_empty",
        "ck_gmail_email_classifications_prompt_version_not_empty",
        "ck_gmail_email_classifications_prompt_sha256_format",
    }.issubset(constraints)

    indexes = {index.name for index in table.indexes}

    assert "ix_gmail_email_classifications_review_status_classified_at" in indexes
