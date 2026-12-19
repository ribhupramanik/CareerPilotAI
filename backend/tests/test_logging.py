import json
import logging
import sys
from datetime import UTC, datetime

from app.core.logging import JsonLogFormatter


def test_formatter_produces_structured_json():
    record = logging.LogRecord(
        name="careerpilot.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Processed %s applications",
        args=(3,),
        exc_info=None,
    )

    formatter = JsonLogFormatter()
    payload = json.loads(formatter.format(record))

    assert payload["level"] == "INFO"
    assert payload["logger"] == "careerpilot.test"
    assert payload["message"] == "Processed 3 applications"

    timestamp = datetime.fromisoformat(payload["timestamp"])

    assert timestamp.tzinfo == UTC
    assert timestamp == datetime.fromtimestamp(record.created, UTC)
    assert "request_id" not in payload
    assert "exception" not in payload


def test_formatter_includes_request_id_when_available():
    logger = logging.getLogger("careerpilot.test")

    record = logger.makeRecord(
        name=logger.name,
        level=logging.INFO,
        fn=__file__,
        lno=1,
        msg="Request completed",
        args=(),
        exc_info=None,
        extra={"request_id": "req-123"},
    )

    formatter = JsonLogFormatter()
    payload = json.loads(formatter.format(record))

    assert payload["request_id"] == "req-123"


def test_formatter_includes_exception_information():
    try:
        raise ValueError("Invalid configuration")
    except ValueError:
        record = logging.LogRecord(
            name="careerpilot.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Configuration failed",
            args=(),
            exc_info=sys.exc_info(),
        )

    formatter = JsonLogFormatter()
    payload = json.loads(formatter.format(record))

    assert payload["level"] == "ERROR"
    assert payload["message"] == "Configuration failed"
    assert "ValueError: Invalid configuration" in payload["exception"]


def test_formatter_includes_allowed_http_metadata():
    logger = logging.getLogger("careerpilot.http")

    record = logger.makeRecord(
        name=logger.name,
        level=logging.INFO,
        fn=__file__,
        lno=1,
        msg="Request completed",
        args=(),
        exc_info=None,
        extra={
            "method": "GET",
            "status_code": 200,
            "duration_ms": 12.5,
            "email_body": "Sensitive test content",
        },
    )

    formatter = JsonLogFormatter()
    payload = json.loads(formatter.format(record))

    assert payload["method"] == "GET"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 12.5
    assert "email_body" not in payload
