import json

import pytest
from pydantic import ValidationError

from app.gmail.application_extraction import (
    ApplicationExtraction,
    ExtractedApplicationField,
)


def create_field():
    return {
        "value": "Nova Analytics",
        "source": "body_text",
        "quote": "Thank you for applying to Nova Analytics.",
    }


def create_extraction():
    return {
        "company_name": create_field(),
        "job_title": {
            "value": "Junior AI Engineer",
            "source": "subject",
            "quote": "Application received - Junior AI Engineer",
        },
        "application_reference": {
            "value": "NA-2026-1042",
            "source": "body_text",
            "quote": "Your application reference is NA-2026-1042.",
        },
    }


def test_extract_complete_application():
    result = ApplicationExtraction.model_validate_json(json.dumps(create_extraction()))

    assert result.company_name.value == "Nova Analytics"
    assert result.company_name.source == "body_text"

    assert result.job_title.value == "Junior AI Engineer"
    assert result.job_title.source == "subject"

    assert result.application_reference.value == "NA-2026-1042"


def test_extraction_supports_completely_unknown_information():
    result = ApplicationExtraction.model_validate(
        {
            "company_name": None,
            "job_title": None,
            "application_reference": None,
        }
    )

    assert result.company_name is None
    assert result.job_title is None
    assert result.application_reference is None


@pytest.mark.parametrize(
    "field_name",
    [
        "company_name",
        "job_title",
        "application_reference",
    ],
)
def test_extraction_supports_individually_unknown_fields(
    field_name,
):
    payload = create_extraction()
    payload[field_name] = None

    result = ApplicationExtraction.model_validate(payload)

    assert getattr(result, field_name) is None


@pytest.mark.parametrize(
    "field_name",
    [
        "company_name",
        "job_title",
        "application_reference",
    ],
)
def test_extraction_requires_explicit_field_values(field_name):
    payload = create_extraction()
    del payload[field_name]

    with pytest.raises(ValidationError):
        ApplicationExtraction.model_validate(payload)


@pytest.mark.parametrize(
    "overrides",
    [
        {"value": ""},
        {"value": "   "},
        {"value": 123},
        {
            "value": "a" * 257,
            "quote": "a" * 257,
        },
        {"source": "sender"},
        {"quote": ""},
        {"quote": "   "},
        {"quote": 123},
        {"quote": "a" * 1025 + "Nova Analytics"},
        {"quote": "Thank you for your application."},
    ],
)
def test_extracted_field_rejects_invalid_values(overrides):
    payload = create_field()
    payload.update(overrides)

    with pytest.raises(ValidationError):
        ExtractedApplicationField.model_validate(payload)


@pytest.mark.parametrize(
    "field_name",
    [
        "value",
        "source",
        "quote",
    ],
)
def test_extracted_field_requires_complete_evidence(field_name):
    payload = create_field()
    del payload[field_name]

    with pytest.raises(ValidationError):
        ExtractedApplicationField.model_validate(payload)


def test_extracted_field_rejects_unexpected_fields():
    payload = create_field()
    payload["confidence"] = 0.99

    with pytest.raises(ValidationError):
        ExtractedApplicationField.model_validate(payload)


def test_extraction_rejects_unexpected_fields():
    payload = create_extraction()
    payload["application_status"] = "accepted"

    with pytest.raises(ValidationError):
        ApplicationExtraction.model_validate(payload)


def test_extracted_field_is_immutable():
    result = ExtractedApplicationField.model_validate(create_field())

    with pytest.raises(ValidationError):
        result.value = "Different company"


def test_application_extraction_is_immutable():
    result = ApplicationExtraction.model_validate(create_extraction())

    with pytest.raises(ValidationError):
        result.company_name = None
