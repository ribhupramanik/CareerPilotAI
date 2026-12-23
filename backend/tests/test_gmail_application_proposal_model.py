from sqlalchemy import DateTime, String, Text, Uuid

from app.db.base import Base
from app.models import GmailApplicationProposal
from app.models.gmail_application_proposal import (
    GmailApplicationProposal as ProposalModel,
)


def test_application_proposal_model_is_registered():
    assert GmailApplicationProposal is ProposalModel

    assert Base.metadata.tables["gmail_application_proposals"] is ProposalModel.__table__


def test_application_proposal_has_required_columns():
    columns = ProposalModel.__table__.columns

    assert set(columns.keys()) == {
        "gmail_email_id",
        "encrypted_proposal",
        "source_category",
        "source_review_status",
        "source_reviewed_at",
        "model_name",
        "prompt_version",
        "prompt_sha256",
        "validator_version",
        "extracted_at",
    }

    assert isinstance(
        columns.gmail_email_id.type,
        Uuid,
    )

    assert isinstance(
        columns.encrypted_proposal.type,
        Text,
    )

    expected_lengths = {
        "source_category": 32,
        "source_review_status": 16,
        "model_name": 128,
        "prompt_version": 32,
        "prompt_sha256": 64,
        "validator_version": 32,
    }

    for name, length in expected_lengths.items():
        assert isinstance(
            columns[name].type,
            String,
        )

        assert columns[name].type.length == length

    for name in (
        "gmail_email_id",
        "encrypted_proposal",
        "source_category",
        "source_review_status",
        "model_name",
        "prompt_version",
        "prompt_sha256",
        "validator_version",
        "extracted_at",
    ):
        assert columns[name].nullable is False

    assert columns.source_reviewed_at.nullable is True

    for name in (
        "source_reviewed_at",
        "extracted_at",
    ):
        assert isinstance(
            columns[name].type,
            DateTime,
        )

        assert columns[name].type.timezone is True


def test_application_proposal_has_one_to_one_classification():
    table = ProposalModel.__table__

    assert list(table.primary_key.columns.keys()) == ["gmail_email_id"]

    foreign_keys = list(table.columns.gmail_email_id.foreign_keys)

    assert len(foreign_keys) == 1

    foreign_key = foreign_keys[0]

    assert foreign_key.target_fullname == ("gmail_email_classifications.gmail_email_id")

    assert foreign_key.ondelete == "CASCADE"


def test_application_proposal_has_required_constraints():
    table = ProposalModel.__table__

    assert table.columns.extracted_at.server_default is not None

    constraints = {constraint.name for constraint in table.constraints}

    assert {
        "ck_gmail_application_proposals_encrypted_proposal_not_empty",
        "ck_gmail_application_proposals_source_category_supported",
        "ck_gmail_application_proposals_source_review_status_supported",
        "ck_gmail_application_proposals_source_review_state_consistent",
        "ck_gmail_application_proposals_model_name_not_empty",
        "ck_gmail_application_proposals_prompt_version_not_empty",
        "ck_gmail_application_proposals_prompt_sha256_format",
        "ck_gmail_application_proposals_validator_version_not_empty",
    }.issubset(constraints)


def test_application_proposal_has_queue_index():
    indexes = {index.name: index for index in ProposalModel.__table__.indexes}

    index = indexes["ix_gmail_application_proposals_extracted_at_email"]

    assert list(index.columns.keys()) == [
        "extracted_at",
        "gmail_email_id",
    ]

    assert index.unique is False
