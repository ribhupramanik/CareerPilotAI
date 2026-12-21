import base64
from datetime import UTC, datetime
from email.header import Header

import pytest

from app.gmail.client import GmailMessage
from app.gmail.content import (
    MAX_BODY_CHARACTERS,
    MAX_MIME_DEPTH,
    GmailEmailContent,
    extract_email_content,
)

RECEIVED_AT = datetime(
    2026,
    12,
    21,
    7,
    30,
    tzinfo=UTC,
)


def create_message(
    payload,
    snippet="Synthetic email snippet",
):
    return GmailMessage(
        id="message-123",
        thread_id="thread-123",
        internal_date=RECEIVED_AT,
        label_ids=("INBOX", "UNREAD"),
        snippet=snippet,
        payload=payload,
    )


def text_part(
    text,
    *,
    mime_type="text/plain",
    charset="utf-8",
    padded=False,
    headers=(),
):
    data = text.encode(charset) if isinstance(text, str) else text

    encoded = base64.urlsafe_b64encode(data).decode("ascii")

    if not padded:
        encoded = encoded.rstrip("=")

    return {
        "mimeType": mime_type,
        "headers": list(headers),
        "body": {
            "data": encoded,
            "size": len(data),
        },
    }


@pytest.mark.parametrize("padded", [True, False])
def test_extractor_returns_normalized_email_content(padded):
    message = create_message(
        text_part(
            "Your application has been received.\r\n\r\nWe will contact you shortly.",
            padded=padded,
            headers=[
                {
                    "name": "Subject",
                    "value": "Application received",
                },
                {
                    "name": "From",
                    "value": "Recruitment <careers@example.com>",
                },
            ],
        )
    )

    content = extract_email_content(message)

    assert isinstance(content, GmailEmailContent)

    assert content.message_id == message.id
    assert content.thread_id == message.thread_id
    assert content.received_at == RECEIVED_AT
    assert content.label_ids == ("INBOX", "UNREAD")

    assert content.subject == "Application received"

    assert content.sender == ("Recruitment <careers@example.com>")

    assert content.body_text == (
        "Your application has been received.\n\nWe will contact you shortly."
    )

    assert content.snippet == message.snippet
    assert content.body_truncated is False


def test_extractor_handles_case_insensitive_email_headers():
    message = create_message(
        text_part(
            "Interview confirmation",
            headers=[
                {
                    "name": "sUbJeCt",
                    "value": "  Interview scheduled  ",
                },
                {
                    "name": "FROM",
                    "value": "HR <hr@example.com>",
                },
            ],
        )
    )

    content = extract_email_content(message)

    assert content.subject == "Interview scheduled"
    assert content.sender == "HR <hr@example.com>"


def test_extractor_decodes_encoded_email_headers():
    encoded_subject = Header(
        "Entretien confirmé",
        "utf-8",
    ).encode()

    encoded_name = Header(
        "Café Careers",
        "utf-8",
    ).encode()

    message = create_message(
        text_part(
            "Interview confirmation",
            headers=[
                {
                    "name": "Subject",
                    "value": encoded_subject,
                },
                {
                    "name": "From",
                    "value": f"{encoded_name} <jobs@example.com>",
                },
            ],
        )
    )

    content = extract_email_content(message)

    assert content.subject == "Entretien confirmé"
    assert content.sender == "Café Careers <jobs@example.com>"


def test_extractor_ignores_malformed_headers():
    message = create_message(
        text_part(
            "Application submitted",
            headers=[
                None,
                "invalid-header",
                {"name": "Subject", "value": 123},
                {"name": 123, "value": "invalid"},
                {"name": "Subject", "value": "   "},
                {"name": "Subject", "value": "Application submitted"},
                {"name": "Subject", "value": "Duplicate subject"},
                {"name": "From", "value": "careers@example.com"},
            ],
        )
    )

    content = extract_email_content(message)

    assert content.subject == "Application submitted"
    assert content.sender == "careers@example.com"


@pytest.mark.parametrize("headers", [None, {}, "invalid"])
def test_extractor_handles_invalid_header_collections(headers):
    payload = text_part("Application submitted")
    payload["headers"] = headers

    content = extract_email_content(create_message(payload))

    assert content.subject is None
    assert content.sender is None

    assert content.body_text == "Application submitted"


def test_extractor_preserves_snippet_when_body_is_unavailable():
    content = extract_email_content(
        create_message(
            {},
            snippet="Thank you for applying",
        )
    )

    assert content.subject is None
    assert content.sender is None
    assert content.body_text == ""
    assert content.snippet == "Thank you for applying"


def test_extractor_prefers_plain_text_in_multipart_alternative():
    message = create_message(
        {
            "mimeType": "multipart/alternative",
            "parts": [
                text_part(
                    "<p>HTML application confirmation</p>",
                    mime_type="text/html",
                ),
                text_part("Plain application confirmation"),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Plain application confirmation"


def test_extractor_uses_html_when_plain_text_is_unavailable():
    message = create_message(
        {
            "mimeType": "multipart/alternative",
            "parts": [
                text_part("   "),
                text_part(
                    "<p>Your application was received.</p>",
                    mime_type="text/html",
                ),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Your application was received."


def test_extractor_converts_html_into_readable_text():
    message = create_message(
        text_part(
            "<html>"
            "<head><title>Hidden title</title>"
            "<style>body { color: red; }</style></head>"
            "<body>"
            "<p>Hello &amp; welcome.</p>"
            "<script>hiddenScript()</script>"
            "<div>Interview scheduled<br>Monday at 10 AM</div>"
            "</body>"
            "</html>",
            mime_type="text/html",
        )
    )

    content = extract_email_content(message)

    assert "Hello & welcome." in content.body_text
    assert "Interview scheduled\nMonday at 10 AM" in content.body_text

    assert "Hidden title" not in content.body_text
    assert "color: red" not in content.body_text
    assert "hiddenScript" not in content.body_text
    assert "<p>" not in content.body_text


def test_extractor_handles_nested_multipart_messages():
    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                {
                    "mimeType": "multipart/related",
                    "parts": [
                        {
                            "mimeType": "multipart/alternative",
                            "parts": [
                                text_part(
                                    "<p>HTML confirmation</p>",
                                    mime_type="text/html",
                                ),
                                text_part("Application received"),
                            ],
                        },
                        {
                            "mimeType": "image/png",
                            "filename": "logo.png",
                            "body": {
                                "attachmentId": "image-attachment",
                            },
                        },
                    ],
                },
                text_part(
                    "<p>We will contact you soon.</p>",
                    mime_type="text/html",
                ),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == ("Application received\n\nWe will contact you soon.")


@pytest.mark.parametrize(
    "attachment_type",
    [
        "filename",
        "disposition",
        "external_attachment",
    ],
)
def test_extractor_excludes_text_attachments(attachment_type):
    attachment = text_part("Sensitive attachment content")

    if attachment_type == "filename":
        attachment["filename"] = "document.txt"

    elif attachment_type == "disposition":
        attachment["headers"] = [
            {
                "name": "Content-Disposition",
                "value": "attachment; filename=document.txt",
            },
        ]

    else:
        attachment["body"]["attachmentId"] = "external-attachment"

    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                text_part("Application received"),
                attachment,
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Application received"

    assert "Sensitive attachment content" not in (content.body_text)


def test_extractor_excludes_non_text_and_attached_messages():
    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                text_part("Application received"),
                text_part(
                    "Binary content",
                    mime_type="image/png",
                ),
                {
                    "mimeType": "message/rfc822",
                    "parts": [
                        text_part("Attached email content"),
                    ],
                },
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Application received"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "invalid-part",
        {},
        {"mimeType": 123},
        {"mimeType": "text/plain"},
        {"mimeType": "text/plain", "body": []},
        {"mimeType": "text/plain", "body": {"data": 123}},
        {"mimeType": "text/plain", "body": {"data": ""}},
        {"mimeType": "text/plain", "body": {"data": "%%%"}},
        {"mimeType": "text/plain", "body": {"data": "a"}},
        {"mimeType": "multipart/mixed", "parts": "invalid"},
    ],
)
def test_extractor_skips_malformed_mime_parts(payload):
    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                payload,
                text_part("Valid application confirmation"),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == ("Valid application confirmation")


def test_extractor_decodes_declared_message_charset():
    message = create_message(
        text_part(
            "Café recruitment",
            charset="iso-8859-1",
            headers=[
                {
                    "name": "Content-Type",
                    "value": "text/plain; charset=iso-8859-1",
                },
            ],
        )
    )

    content = extract_email_content(message)

    assert content.body_text == "Café recruitment"


def test_extractor_falls_back_to_utf8_for_unknown_charset():
    message = create_message(
        text_part(
            "Café recruitment",
            headers=[
                {
                    "name": "Content-Type",
                    "value": "text/plain; charset=unknown-charset",
                },
            ],
        )
    )

    content = extract_email_content(message)

    assert content.body_text == "Café recruitment"


def test_extractor_handles_invalid_encoded_text_bytes():
    message = create_message(text_part(b"Application received \xff"))

    content = extract_email_content(message)

    assert content.body_text == "Application received \ufffd"


def test_extractor_limits_mime_nesting_depth():
    nested = text_part("Excessively nested message")

    for _ in range(MAX_MIME_DEPTH + 2):
        nested = {
            "mimeType": "multipart/mixed",
            "parts": [nested],
        }

    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                nested,
                text_part("Valid message"),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Valid message"


def test_extractor_truncates_oversized_email_content():
    message = create_message(text_part("x" * (MAX_BODY_CHARACTERS + 100)))

    content = extract_email_content(message)

    assert len(content.body_text) == MAX_BODY_CHARACTERS
    assert content.body_truncated is True


def test_email_content_representation_excludes_private_data():
    message = create_message(
        text_part(
            "Sensitive application information",
            headers=[
                {
                    "name": "Subject",
                    "value": "Private interview invitation",
                },
                {
                    "name": "From",
                    "value": "private-sender@example.com",
                },
            ],
        ),
        snippet="Sensitive email preview",
    )

    content = extract_email_content(message)

    representation = repr(content)

    assert "Sensitive application information" not in representation
    assert "Private interview invitation" not in representation
    assert "private-sender@example.com" not in representation
    assert "Sensitive email preview" not in representation


def test_extractor_handles_inline_content_and_removes_null_characters():
    payload = text_part(
        "Application\x00 received",
        headers=[
            {
                "name": "Content-Disposition",
                "value": "inline",
            },
            {
                "name": "Content-Type",
                "value": "text/plain",
            },
            {
                "name": "Subject",
                "value": "Application\x00 received",
            },
        ],
    )

    payload["filename"] = ""

    content = extract_email_content(
        create_message(
            payload,
            snippet="Application\x00 preview",
        )
    )

    assert content.body_text == "Application received"
    assert content.subject == "Application received"
    assert content.snippet == "Application preview"


def test_extractor_combines_multiple_html_parts():
    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                text_part(
                    "<template><span>Hidden content</span></template><p>Application received</p>",
                    mime_type="text/html",
                ),
                text_part(
                    "<p>Interview details will follow.</p>",
                    mime_type="text/html",
                ),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == ("Application received\n\nInterview details will follow.")

    assert "Hidden content" not in content.body_text


def test_extractor_handles_malformed_encoded_header():
    malformed_header = "=?utf-8?b?a?="

    message = create_message(
        text_part(
            "Application received",
            headers=[
                {
                    "name": "Subject",
                    "value": malformed_header,
                },
            ],
        )
    )

    content = extract_email_content(message)

    assert content.subject == malformed_header
    assert content.body_text == "Application received"


def test_extractor_handles_malformed_html():
    message = create_message(
        text_part(
            "<![invalid]>",
            mime_type="text/html",
        )
    )

    content = extract_email_content(message)

    assert content.body_text == ""


def test_extractor_excludes_attached_multipart_content():
    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                text_part("Application received"),
                {
                    "mimeType": "multipart/mixed",
                    "body": {
                        "attachmentId": "attached-multipart",
                    },
                    "parts": [
                        text_part("Private attached document"),
                    ],
                },
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Application received"


@pytest.mark.parametrize(
    "exception_type",
    [ValueError, AssertionError],
)
def test_extractor_recovers_from_html_parser_failure(
    monkeypatch,
    exception_type,
):
    def fail_feed(self, html):
        raise exception_type("Synthetic HTML parser failure")

    monkeypatch.setattr(
        "app.gmail.content._HTMLTextParser.feed",
        fail_feed,
    )

    message = create_message(
        {
            "mimeType": "multipart/mixed",
            "parts": [
                text_part(
                    "<p>Application details</p>",
                    mime_type="text/html",
                ),
                text_part("Valid application confirmation"),
            ],
        }
    )

    content = extract_email_content(message)

    assert content.body_text == "Valid application confirmation"
