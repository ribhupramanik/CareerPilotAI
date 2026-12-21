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
    GmailMessagePage,
    GmailMessageReference,
    GmailQuotaError,
)

ACCESS_TOKEN = SecretStr("synthetic-gmail-access-token")


def list_messages(handler, **overrides):
    values = {
        "access_token": ACCESS_TOKEN,
    }

    values.update(overrides)

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
        trust_env=False,
    ) as client:
        return GmailClient(client).list_messages(**values)


def test_client_lists_gmail_messages():
    def handler(request):
        assert request.method == "GET"

        assert str(request.url.copy_with(query=None)) == GMAIL_MESSAGES_URL

        assert GMAIL_MESSAGES_URL == ("https://gmail.googleapis.com/gmail/v1/users/me/messages")

        assert request.headers["Authorization"] == (f"Bearer {ACCESS_TOKEN.get_secret_value()}")

        assert request.headers["Accept"] == "application/json"

        assert dict(request.url.params) == {
            "maxResults": "100",
            "includeSpamTrash": "false",
        }

        assert request.extensions["timeout"]["connect"] == 10.0
        assert request.extensions["timeout"]["read"] == 10.0

        return httpx.Response(
            200,
            json={
                "messages": [
                    {
                        "id": "message-1",
                        "threadId": "thread-1",
                    },
                    {
                        "id": "message-2",
                        "threadId": "thread-2",
                    },
                ],
                "nextPageToken": "next-page-token",
                "resultSizeEstimate": 42,
            },
        )

    result = list_messages(handler)

    assert isinstance(result, GmailMessagePage)

    assert result.messages == (
        GmailMessageReference(
            id="message-1",
            thread_id="thread-1",
        ),
        GmailMessageReference(
            id="message-2",
            thread_id="thread-2",
        ),
    )

    assert result.next_page_token == "next-page-token"
    assert result.result_size_estimate == 42


def test_client_supports_search_and_pagination():
    query = 'newer_than:30d subject:"application received"'

    def handler(request):
        assert dict(request.url.params) == {
            "maxResults": "25",
            "includeSpamTrash": "false",
            "q": query,
            "pageToken": "previous-page-token",
        }

        return httpx.Response(
            200,
            json={
                "messages": [
                    {
                        "id": "message-3",
                        "threadId": "thread-3",
                    },
                ],
                "resultSizeEstimate": 1,
            },
        )

    result = list_messages(
        handler,
        query=query,
        page_token="previous-page-token",
        max_results=25,
    )

    assert len(result.messages) == 1
    assert result.messages[0].id == "message-3"
    assert result.next_page_token is None
    assert result.result_size_estimate == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"resultSizeEstimate": 0},
        {"messages": [], "resultSizeEstimate": 0},
    ],
)
def test_client_handles_empty_mailbox_results(payload):
    result = list_messages(lambda request: httpx.Response(200, json=payload))

    assert result.messages == ()
    assert result.next_page_token is None

    assert result.result_size_estimate == payload.get("resultSizeEstimate")


def test_client_accepts_response_without_result_estimate():
    result = list_messages(
        lambda request: httpx.Response(
            200,
            json={
                "messages": [
                    {
                        "id": "message-1",
                        "threadId": "thread-1",
                    },
                ],
            },
        )
    )

    assert len(result.messages) == 1
    assert result.result_size_estimate is None


@pytest.mark.parametrize("max_results", [1, 500])
def test_client_accepts_valid_page_size_boundaries(max_results):
    def handler(request):
        assert request.url.params["maxResults"] == str(max_results)

        return httpx.Response(
            200,
            json={"resultSizeEstimate": 0},
        )

    result = list_messages(
        handler,
        max_results=max_results,
    )

    assert result.messages == ()


@pytest.mark.parametrize(
    "max_results",
    [0, -1, 501, True, 1.5, "100"],
)
def test_client_rejects_invalid_page_sizes(max_results):
    handler = Mock()

    with pytest.raises(GmailAPIError):
        list_messages(
            handler,
            max_results=max_results,
        )

    handler.assert_not_called()


@pytest.mark.parametrize(
    "token",
    [
        "",
        "   ",
        "invalid token",
        "invalid\r\ntoken",
        "invalid-é-token",
    ],
)
def test_client_rejects_invalid_access_token(token):
    handler = Mock()

    with pytest.raises(GmailAPIError):
        list_messages(
            handler,
            access_token=SecretStr(token),
        )

    handler.assert_not_called()


@pytest.mark.parametrize(
    "overrides",
    [
        {"query": ""},
        {"query": "   "},
        {"query": 123},
        {"page_token": ""},
        {"page_token": "   "},
        {"page_token": 123},
    ],
)
def test_client_rejects_invalid_search_parameters(overrides):
    handler = Mock()

    with pytest.raises(GmailAPIError):
        list_messages(
            handler,
            **overrides,
        )

    handler.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "invalid-response",
        {"messages": None},
        {"messages": "invalid"},
        {"messages": [{}]},
        {"messages": ["invalid"]},
        {
            "messages": [{"id": "", "threadId": "thread-1"}],
        },
        {
            "messages": [{"id": 123, "threadId": "thread-1"}],
        },
        {
            "messages": [{"id": "message-1"}],
        },
        {
            "messages": [{"id": "message-1", "threadId": "   "}],
        },
        {"nextPageToken": 123},
        {"nextPageToken": ""},
        {"resultSizeEstimate": -1},
        {"resultSizeEstimate": True},
        {"resultSizeEstimate": "42"},
        {"resultSizeEstimate": 2**32},
    ],
)
def test_client_rejects_invalid_message_list_response(payload):
    with pytest.raises(GmailAPIError):
        list_messages(
            lambda request: httpx.Response(
                200,
                json=payload,
            )
        )


def test_client_rejects_invalid_json_response():
    with pytest.raises(GmailAPIError):
        list_messages(
            lambda request: httpx.Response(
                200,
                content=b"invalid-json",
            )
        )


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (400, GmailAPIError),
        (401, GmailAuthenticationError),
        (403, GmailForbiddenError),
        (404, GmailAPIError),
        (429, GmailQuotaError),
        (500, GmailAPIError),
        (503, GmailAPIError),
    ],
)
def test_client_handles_gmail_http_errors(
    status_code,
    expected_error,
):
    with pytest.raises(expected_error) as error:
        list_messages(
            lambda request: httpx.Response(
                status_code,
                json={
                    "error": {
                        "message": "sensitive-provider-detail",
                        "errors": [
                            {
                                "reason": "unknown",
                            },
                        ],
                    },
                },
            )
        )

    assert "sensitive-provider-detail" not in str(error.value)
    assert ACCESS_TOKEN.get_secret_value() not in str(error.value)


@pytest.mark.parametrize(
    "reason",
    [
        "rateLimitExceeded",
        "userRateLimitExceeded",
        "dailyLimitExceeded",
    ],
)
def test_client_identifies_gmail_quota_errors(reason):
    with pytest.raises(GmailQuotaError):
        list_messages(
            lambda request: httpx.Response(
                403,
                json={
                    "error": {
                        "errors": [
                            {
                                "reason": reason,
                            },
                        ],
                    },
                },
            )
        )


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"error": "invalid"},
        {"error": {"errors": "invalid"}},
        {"error": {"errors": ["invalid"]}},
        {"error": {"errors": [{"reason": []}]}},
    ],
)
def test_client_handles_malformed_forbidden_response(payload):
    with pytest.raises(GmailForbiddenError):
        list_messages(
            lambda request: httpx.Response(
                403,
                json=payload,
            )
        )


def test_client_handles_non_json_forbidden_response():
    with pytest.raises(GmailForbiddenError):
        list_messages(
            lambda request: httpx.Response(
                403,
                content=b"invalid-response",
            )
        )


def test_client_does_not_follow_redirects():
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(
            302,
            headers={
                "Location": "https://untrusted.example/messages",
            },
        )

    with pytest.raises(GmailAPIError):
        list_messages(handler)

    assert len(requests) == 1
    assert requests[0].url.host == "gmail.googleapis.com"


@pytest.mark.parametrize(
    "exception_type",
    [
        httpx.ConnectError,
        httpx.ReadTimeout,
    ],
)
def test_client_handles_transport_failures(exception_type):
    def handler(request):
        raise exception_type(
            "sensitive-transport-detail",
            request=request,
        )

    with pytest.raises(GmailAPIError) as error:
        list_messages(handler)

    assert "sensitive-transport-detail" not in str(error.value)
    assert ACCESS_TOKEN.get_secret_value() not in str(error.value)
