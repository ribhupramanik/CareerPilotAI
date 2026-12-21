import re
from dataclasses import dataclass
from typing import NoReturn

import httpx
from pydantic import SecretStr

GMAIL_MESSAGES_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages"

GMAIL_REQUEST_TIMEOUT = 10.0

DEFAULT_PAGE_SIZE = 100
MAX_PAGE_SIZE = 500

ACCESS_TOKEN_PATTERN = re.compile(r"[!-~]+")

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


@dataclass(frozen=True, slots=True)
class GmailMessageReference:
    id: str
    thread_id: str


@dataclass(frozen=True, slots=True)
class GmailMessagePage:
    messages: tuple[GmailMessageReference, ...]
    next_page_token: str | None
    result_size_estimate: int | None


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
