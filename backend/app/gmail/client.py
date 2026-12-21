import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, NoReturn

import httpx
from pydantic import SecretStr

GMAIL_MESSAGES_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages"

GMAIL_REQUEST_TIMEOUT = 10.0

DEFAULT_PAGE_SIZE = 100
MAX_PAGE_SIZE = 500

ACCESS_TOKEN_PATTERN = re.compile(r"[!-~]+")

MESSAGE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
INTERNAL_DATE_PATTERN = re.compile(r"[0-9]+")

QUOTA_ERROR_REASONS = (
    "rateLimitExceeded",
    "userRateLimitExceeded",
    "dailyLimitExceeded",
)


class GmailAPIError(RuntimeError):
    pass


class GmailAuthenticationError(GmailAPIError):
    pass


class GmailForbiddenError(GmailAPIError):
    pass


class GmailQuotaError(GmailAPIError):
    pass


class GmailMessageNotFoundError(GmailAPIError):
    pass


@dataclass(frozen=True, slots=True)
class GmailMessageReference:
    id: str
    thread_id: str


@dataclass(frozen=True, slots=True)
class GmailMessagePage:
    messages: tuple[GmailMessageReference, ...]
    next_page_token: str | None
    result_size_estimate: int | None


@dataclass(frozen=True, slots=True)
class GmailMessage:
    id: str
    thread_id: str
    internal_date: datetime
    label_ids: tuple[str, ...]
    snippet: str = field(repr=False)
    payload: dict[str, Any] = field(repr=False)


def _require_nonempty_string(
    value: object,
    error_message: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GmailAPIError(error_message)

    return value


def _is_quota_error(response: httpx.Response) -> bool:
    try:
        payload = response.json()

    except ValueError:
        return False

    if not isinstance(payload, dict):
        return False

    error = payload.get("error")

    if not isinstance(error, dict):
        return False

    details = error.get("errors")

    if not isinstance(details, list):
        return False

    for detail in details:
        if isinstance(detail, dict) and detail.get("reason") in QUOTA_ERROR_REASONS:
            return True

    return False


def _raise_gmail_http_error(
    response: httpx.Response,
) -> NoReturn:
    if response.status_code == 401:
        raise GmailAuthenticationError("Gmail authentication failed")

    if response.status_code == 404:
        raise GmailMessageNotFoundError("Gmail message was not found")

    if response.status_code == 429:
        raise GmailQuotaError("Gmail API quota limit reached")

    if response.status_code == 403:
        if _is_quota_error(response):
            raise GmailQuotaError("Gmail API quota limit reached")

        raise GmailForbiddenError("Gmail API access is forbidden")

    raise GmailAPIError("Gmail API request failed")


def _parse_message_page(
    payload: object,
) -> GmailMessagePage:
    if not isinstance(payload, dict):
        raise GmailAPIError("Invalid Gmail message list response")

    raw_messages = payload.get("messages", [])

    if not isinstance(raw_messages, list):
        raise GmailAPIError("Invalid Gmail message collection")

    messages = []

    for raw_message in raw_messages:
        if not isinstance(raw_message, dict):
            raise GmailAPIError("Invalid Gmail message reference")

        message_id = _require_nonempty_string(
            raw_message.get("id"),
            "Invalid Gmail message identifier",
        )

        thread_id = _require_nonempty_string(
            raw_message.get("threadId"),
            "Invalid Gmail thread identifier",
        )

        messages.append(
            GmailMessageReference(
                id=message_id,
                thread_id=thread_id,
            )
        )

    next_page_token = None

    if "nextPageToken" in payload:
        next_page_token = _require_nonempty_string(
            payload["nextPageToken"],
            "Invalid Gmail pagination token",
        )

    result_size_estimate = None

    if "resultSizeEstimate" in payload:
        estimate = payload["resultSizeEstimate"]

        if (
            isinstance(estimate, bool)
            or not isinstance(estimate, int)
            or not 0 <= estimate <= 2**32 - 1
        ):
            raise GmailAPIError("Invalid Gmail result size estimate")

        result_size_estimate = estimate

    return GmailMessagePage(
        messages=tuple(messages),
        next_page_token=next_page_token,
        result_size_estimate=result_size_estimate,
    )


def _parse_internal_date(value: object) -> datetime:
    if not isinstance(value, str) or INTERNAL_DATE_PATTERN.fullmatch(value) is None:
        raise GmailAPIError("Invalid Gmail message timestamp")

    try:
        return datetime(
            1970,
            1,
            1,
            tzinfo=UTC,
        ) + timedelta(milliseconds=int(value))

    except (ValueError, OverflowError):
        raise GmailAPIError("Invalid Gmail message timestamp") from None


def _parse_message(
    payload: object,
    expected_message_id: str,
) -> GmailMessage:
    if not isinstance(payload, dict):
        raise GmailAPIError("Invalid Gmail message response")

    message_id = _require_nonempty_string(
        payload.get("id"),
        "Invalid Gmail message identifier",
    )

    if message_id != expected_message_id:
        raise GmailAPIError("Gmail message identifier does not match request")

    thread_id = _require_nonempty_string(
        payload.get("threadId"),
        "Invalid Gmail thread identifier",
    )

    internal_date = _parse_internal_date(payload.get("internalDate"))

    raw_label_ids = payload.get("labelIds", [])

    if not isinstance(raw_label_ids, list):
        raise GmailAPIError("Invalid Gmail message labels")

    label_ids = tuple(
        _require_nonempty_string(
            label_id,
            "Invalid Gmail label identifier",
        )
        for label_id in raw_label_ids
    )

    snippet = payload.get("snippet", "")

    if not isinstance(snippet, str):
        raise GmailAPIError("Invalid Gmail message snippet")

    message_payload = payload.get("payload")

    if not isinstance(message_payload, dict):
        raise GmailAPIError("Invalid Gmail message payload")

    return GmailMessage(
        id=message_id,
        thread_id=thread_id,
        internal_date=internal_date,
        label_ids=label_ids,
        snippet=snippet,
        payload=message_payload,
    )


class GmailClient:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def list_messages(
        self,
        *,
        access_token: SecretStr,
        query: str | None = None,
        page_token: str | None = None,
        max_results: int = DEFAULT_PAGE_SIZE,
    ) -> GmailMessagePage:
        if (
            isinstance(max_results, bool)
            or not isinstance(max_results, int)
            or not 1 <= max_results <= MAX_PAGE_SIZE
        ):
            raise GmailAPIError("Invalid Gmail page size")

        params = {
            "maxResults": str(max_results),
            "includeSpamTrash": "false",
        }

        if query is not None:
            params["q"] = _require_nonempty_string(
                query,
                "Invalid Gmail search query",
            )

        if page_token is not None:
            params["pageToken"] = _require_nonempty_string(
                page_token,
                "Invalid Gmail pagination token",
            )

        payload = self._get_json(
            url=GMAIL_MESSAGES_URL,
            access_token=access_token,
            params=params,
        )

        return _parse_message_page(payload)

    def get_message(
        self,
        *,
        access_token: SecretStr,
        message_id: str,
    ) -> GmailMessage:
        if not isinstance(message_id, str) or MESSAGE_ID_PATTERN.fullmatch(message_id) is None:
            raise GmailAPIError("Invalid Gmail message identifier")

        payload = self._get_json(
            url=f"{GMAIL_MESSAGES_URL}/{message_id}",
            access_token=access_token,
            params={
                "format": "full",
            },
        )

        return _parse_message(
            payload,
            expected_message_id=message_id,
        )

    def _get_json(
        self,
        *,
        url: str,
        access_token: SecretStr,
        params: dict[str, str],
    ) -> object:
        token = access_token.get_secret_value()

        if ACCESS_TOKEN_PATTERN.fullmatch(token) is None:
            raise GmailAPIError("Invalid Gmail access token")

        try:
            response = self._client.get(
                url,
                params=params,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                },
                timeout=GMAIL_REQUEST_TIMEOUT,
                follow_redirects=False,
            )

        except httpx.RequestError:
            raise GmailAPIError("Unable to communicate with Gmail API") from None

        if response.status_code != 200:
            _raise_gmail_http_error(response)

        try:
            return response.json()

        except ValueError:
            raise GmailAPIError("Invalid Gmail API response") from None
