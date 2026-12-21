import base64
import binascii
import re
from dataclasses import dataclass, field
from datetime import datetime
from email.errors import HeaderParseError
from email.header import decode_header
from email.message import Message
from html.parser import HTMLParser
from typing import Any

from app.gmail.client import GmailMessage

MAX_BODY_CHARACTERS = 50_000
MAX_MIME_DEPTH = 20

BASE64URL_PATTERN = re.compile(r"[A-Za-z0-9_-]+={0,2}")

HIDDEN_HTML_TAGS = frozenset(
    {
        "head",
        "script",
        "style",
        "title",
        "template",
        "noscript",
        "iframe",
        "object",
        "svg",
    }
)

HTML_BREAK_TAGS = frozenset(
    {
        "address",
        "article",
        "blockquote",
        "br",
        "div",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)


@dataclass(frozen=True, slots=True)
class GmailEmailContent:
    message_id: str
    thread_id: str
    received_at: datetime
    label_ids: tuple[str, ...]
    subject: str | None = field(repr=False)
    sender: str | None = field(repr=False)
    body_text: str = field(repr=False)
    snippet: str = field(repr=False)
    body_truncated: bool


@dataclass(frozen=True, slots=True)
class _BodyPart:
    text: str = field(repr=False)
    has_plain_text: bool


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)

        self._text_parts: list[str] = []
        self._hidden_tags: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag in HIDDEN_HTML_TAGS:
            self._hidden_tags.append(tag)

            return

        if not self._hidden_tags and tag in HTML_BREAK_TAGS:
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._hidden_tags:
            if tag == self._hidden_tags[-1]:
                self._hidden_tags.pop()

            return

        if tag in HTML_BREAK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden_tags:
            self._text_parts.append(data)

    def get_text(self) -> str:
        return "".join(self._text_parts)


def _normalize_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    lines = [" ".join(line.split()) for line in text.split("\n")]

    normalized = "\n".join(lines)

    return re.sub(
        r"\n{3,}",
        "\n\n",
        normalized,
    ).strip()


def _normalize_header(value: str) -> str | None:
    normalized = " ".join(value.replace("\x00", "").split())

    return normalized or None


def _get_raw_header(
    part: dict[str, Any],
    name: str,
) -> str | None:
    headers = part.get("headers", [])

    if not isinstance(headers, list):
        return None

    for header in headers:
        if not isinstance(header, dict):
            continue

        header_name = header.get("name")
        value = header.get("value")

        if not isinstance(header_name, str) or header_name.casefold() != name.casefold():
            continue

        if isinstance(value, str) and value.strip():
            return value

    return None


def _decode_bytes(
    data: bytes,
    charset: str,
) -> str:
    try:
        return data.decode(
            charset,
            errors="replace",
        )

    except (LookupError, UnicodeError):
        return data.decode(
            "utf-8",
            errors="replace",
        )


def _get_decoded_header(
    part: dict[str, Any],
    name: str,
) -> str | None:
    value = _get_raw_header(part, name)

    if value is None:
        return None

    try:
        decoded_parts = decode_header(value)

    except HeaderParseError:
        return _normalize_header(value)

    decoded = "".join(
        item if isinstance(item, str) else _decode_bytes(item, charset or "utf-8")
        for item, charset in decoded_parts
    )

    return _normalize_header(decoded)


def _get_message_charset(
    part: dict[str, Any],
) -> str:
    content_type = _get_raw_header(
        part,
        "Content-Type",
    )

    if content_type is None:
        return "utf-8"

    message = Message()

    message["Content-Type"] = content_type

    return message.get_content_charset() or "utf-8"


def _decode_part_body(
    part: dict[str, Any],
) -> str:
    body = part.get("body")

    if not isinstance(body, dict):
        return ""

    data = body.get("data")

    if not isinstance(data, str) or BASE64URL_PATTERN.fullmatch(data) is None:
        return ""

    padded_data = data + "=" * (-len(data) % 4)

    try:
        decoded = base64.b64decode(
            padded_data,
            altchars=b"-_",
            validate=True,
        )

    except (binascii.Error, ValueError):
        return ""

    return _decode_bytes(
        decoded,
        _get_message_charset(part),
    )


def _html_to_text(html: str) -> str:
    parser = _HTMLTextParser()

    try:
        parser.feed(html)
        parser.close()

    except (ValueError, AssertionError):
        return ""

    return parser.get_text()


def _extract_mime_part(
    part: object,
    depth: int,
) -> _BodyPart | None:
    if depth > MAX_MIME_DEPTH or not isinstance(part, dict):
        return None

    filename = part.get("filename")

    if isinstance(filename, str) and filename.strip():
        return None

    disposition = _get_raw_header(
        part,
        "Content-Disposition",
    )

    if disposition is not None and disposition.split(";", 1)[0].strip().lower() == "attachment":
        return None

    body = part.get("body")

    if isinstance(body, dict) and body.get("attachmentId"):
        return None

    mime_type = part.get("mimeType")

    if not isinstance(mime_type, str):
        return None

    mime_type = mime_type.strip().lower()

    if mime_type.startswith("multipart/"):
        raw_parts = part.get("parts", [])

        if not isinstance(raw_parts, list):
            return None

        extracted_parts = []

        for raw_part in raw_parts:
            extracted = _extract_mime_part(
                raw_part,
                depth + 1,
            )

            if extracted is None:
                continue

            if mime_type == "multipart/alternative" and extracted.has_plain_text:
                return extracted

            extracted_parts.append(extracted)

        if not extracted_parts:
            return None

        if mime_type == "multipart/alternative":
            return extracted_parts[0]

        return _BodyPart(
            text="\n\n".join(extracted.text for extracted in extracted_parts),
            has_plain_text=any(extracted.has_plain_text for extracted in extracted_parts),
        )

    if mime_type not in {"text/plain", "text/html"}:
        return None

    text = _decode_part_body(part)

    if mime_type == "text/html":
        text = _html_to_text(text)

    text = _normalize_text(text)

    if not text:
        return None

    return _BodyPart(
        text=text,
        has_plain_text=mime_type == "text/plain",
    )


def extract_email_content(
    message: GmailMessage,
) -> GmailEmailContent:
    extracted = _extract_mime_part(
        message.payload,
        depth=0,
    )

    body_text = extracted.text if extracted is not None else ""

    body_truncated = len(body_text) > MAX_BODY_CHARACTERS

    return GmailEmailContent(
        message_id=message.id,
        thread_id=message.thread_id,
        received_at=message.internal_date,
        label_ids=message.label_ids,
        subject=_get_decoded_header(
            message.payload,
            "Subject",
        ),
        sender=_get_decoded_header(
            message.payload,
            "From",
        ),
        body_text=body_text[:MAX_BODY_CHARACTERS],
        snippet=message.snippet.replace("\x00", ""),
        body_truncated=body_truncated,
    )
