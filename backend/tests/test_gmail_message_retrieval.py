from datetime import UTC, datetime
from unittest.mock import Mock

import httpx
import pytest
from pydantic import SecretStr

from app.gmail.client import (
    GMAIL_MESSAGES_URL,
    GmailAPIError,
    GmailAuthenticationError,
    GmailClient,
    GmailForbiddenError,
    GmailMessage,
    GmailMessageNotFoundError,
    GmailQuotaError,
)

ACCESS_TOKEN = SecretStr("synthetic-gmail-access-token")
MESSAGE_ID = "test-message-123"
THREAD_ID = "test-thread-123"

MESSAGE_DATE = datetime(
    2026,
    12,
    21,
    7,
    30,
    15,
    123000,
    tzinfo=UTC,
)


def create_message_payload():
    return {
        "id": MESSAGE_ID,
        "threadId": THREAD_ID,
        "internalDate": str(int(MESSAGE_DATE.timestamp() * 1000)),
        "labelIds": ["INBOX", "UNREAD"],
        "snippet": "Sensitive synthetic application confirmation",
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": [
                {
                    "name": "From",
                    "value": "Recruitment <careers@example.com>",
                },
                {
                    "name": "Subject",
                    "value": "Application received",
                },
            ],
            "parts": [
                {
                    "mimeType": "text/plain",
                    "body": {
                        "data": "SGVsbG8",
                        "size": 5,
                    },
                },
                {
                    "mimeType": "text/html",
                    "body": {
                        "data": "PHA-SGVsbG88L3A-",
                        "size": 12,
                    },
                },
            ],
        },
    }


def get_message(handler, **overrides):
    values = {
        "access_token": ACCESS_TOKEN,
        "message_id": MESSAGE_ID,
    }

    values.update(overrides)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        trust_env=False,
    ) as client:
        return GmailClient(client).get_message(**values)


def test_client_retrieves_full_gmail_message():
    payload = create_message_payload()

    def handler(request):
        assert request.method == "GET"

        assert str(request.url.copy_with(query=None)) == (f"{GMAIL_MESSAGES_URL}/{MESSAGE_ID}")

        assert dict(request.url.params) == {
            "format": "full",
        }

        assert request.headers["Authorization"] == (f"Bearer {ACCESS_TOKEN.get_secret_value()}")

        assert request.headers["Accept"] == "application/json"

        return httpx.Response(
            200,
            json=payload,
        )

    result = get_message(handler)

    assert isinstance(result, GmailMessage)

    assert result.id == MESSAGE_ID
    assert result.thread_id == THREAD_ID
    assert result.internal_date == MESSAGE_DATE

    assert result.label_ids == (
        "INBOX",
        "UNREAD",
    )

    assert result.snippet == payload["snippet"]

    assert result.payload == payload["payload"]


def test_message_representation_does_not_expose_email_content():
    payload = create_message_payload()

    result = get_message(
        lambda request: httpx.Response(
            200,
            json=payload,
        )
    )

    representation = repr(result)

    assert payload["snippet"] not in representation
    assert "careers@example.com" not in representation
    assert "Application received" not in representation
    assert "SGVsbG8" not in representation
    assert ACCESS_TOKEN.get_secret_value() not in representation


def test_client_handles_missing_optional_message_fields():
    payload = create_message_payload()

    payload.pop("labelIds")
    payload.pop("snippet")

    result = get_message(
        lambda request: httpx.Response(
            200,
            json=payload,
        )
    )

    assert result.label_ids == ()
    assert result.snippet == ""


def test_client_accepts_epoch_timestamp():
    payload = create_message_payload()

    payload["internalDate"] = "0"

    result = get_message(
        lambda request: httpx.Response(
            200,
            json=payload,
        )
    )

    assert result.internal_date == datetime(
        1970,
        1,
        1,
        tzinfo=UTC,
    )


@pytest.mark.parametrize(
    "message_id",
    [
        "",
        "   ",
        "../profile",
        "message/another-message",
        "message?format=raw",
        "https://untrusted.example/message",
        "message#fragment",
        123,
    ],
)
def test_client_rejects_invalid_message_identifiers(message_id):
    handler = Mock()

    with pytest.raises(GmailAPIError):
        get_message(
            handler,
            message_id=message_id,
        )

    handler.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "invalid-response",
        None,
    ],
)
def test_client_rejects_invalid_message_response(payload):
    with pytest.raises(GmailAPIError):
        get_message(
            lambda request: httpx.Response(
                200,
                json=payload,
            )
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", ""),
        ("id", 123),
        ("id", "different-message-id"),
        ("threadId", ""),
        ("threadId", 123),
        ("payload", None),
        ("payload", []),
        ("snippet", 123),
        ("snippet", None),
        ("labelIds", None),
        ("labelIds", "INBOX"),
        ("labelIds", ["INBOX", 123]),
        ("labelIds", ["INBOX", ""]),
        ("internalDate", None),
        ("internalDate", 123),
        ("internalDate", ""),
        ("internalDate", "-1"),
        ("internalDate", "invalid-date"),
        ("internalDate", "123.45"),
        ("internalDate", "9" * 30),
        ("internalDate", "9" * 5000),
    ],
)
def test_client_rejects_invalid_message_fields(field, value):
    payload = create_message_payload()

    payload[field] = value

    with pytest.raises(GmailAPIError):
        get_message(
            lambda request: httpx.Response(
                200,
                json=payload,
            )
        )


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "threadId",
        "internalDate",
        "payload",
    ],
)
def test_client_rejects_missing_required_message_fields(field):
    payload = create_message_payload()

    payload.pop(field)

    with pytest.raises(GmailAPIError):
        get_message(
            lambda request: httpx.Response(
                200,
                json=payload,
            )
        )


def test_client_handles_deleted_or_unavailable_message():
    with pytest.raises(GmailMessageNotFoundError) as error:
        get_message(
            lambda request: httpx.Response(
                404,
                json={
                    "error": {
                        "message": "sensitive-provider-detail",
                    },
                },
            )
        )

    assert "sensitive-provider-detail" not in str(error.value)


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (401, GmailAuthenticationError),
        (403, GmailForbiddenError),
        (429, GmailQuotaError),
        (500, GmailAPIError),
    ],
)
def test_client_handles_message_retrieval_errors(
    status_code,
    expected_error,
):
    with pytest.raises(expected_error):
        get_message(
            lambda request: httpx.Response(
                status_code,
                json={
                    "error": {
                        "message": "sensitive-provider-detail",
                    },
                },
            )
        )


def test_client_does_not_follow_message_retrieval_redirects():
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(
            302,
            headers={
                "Location": "https://untrusted.example/message",
            },
        )

    with pytest.raises(GmailAPIError):
        get_message(handler)

    assert len(requests) == 1
    assert requests[0].url.host == "gmail.googleapis.com"
