import json
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.core.encryption import TokenCipher
from app.gmail.content import (
    MAX_BODY_CHARACTERS,
    GmailEmailContent,
)
from app.gmail.encryption import (
    GmailContentCipher,
    GmailContentEncryptionError,
    create_gmail_content_cipher,
)


@pytest.fixture
def underlying_cipher():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    return TokenCipher(key)


@pytest.fixture
def content_cipher(underlying_cipher):
    return GmailContentCipher(underlying_cipher)


@pytest.fixture
def email_context():
    return {
        "user_id": uuid4(),
        "account_id": uuid4(),
    }


@pytest.fixture
def email_content():
    return GmailEmailContent(
        message_id="message-123",
        thread_id="thread-123",
        received_at=datetime(
            2026,
            12,
            21,
            10,
            30,
            tzinfo=UTC,
        ),
        label_ids=("INBOX", "UNREAD"),
        subject="Private application confirmation",
        sender="Café Careers <jobs@example.com>",
        body_text=("Your application has been received.\n\nWe will contact you shortly."),
        snippet="Private email preview",
        body_truncated=False,
    )


def encrypt_content(cipher, context, content):
    return cipher.encrypt(
        **context,
        content=content,
    )


def decrypt_content(
    cipher,
    context,
    content,
    ciphertext,
):
    return cipher.decrypt(
        **context,
        message_id=content.message_id,
        ciphertext=ciphertext,
    )


def test_cipher_encrypts_and_restores_complete_email_content(
    content_cipher,
    email_context,
    email_content,
):
    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        email_content,
    )

    assert isinstance(ciphertext, str)
    assert ciphertext

    assert email_content.subject not in ciphertext
    assert email_content.sender not in ciphertext
    assert email_content.body_text not in ciphertext
    assert email_content.snippet not in ciphertext

    decrypted = decrypt_content(
        content_cipher,
        email_context,
        email_content,
        ciphertext,
    )

    assert isinstance(decrypted, GmailEmailContent)
    assert decrypted == email_content

    assert email_content.body_text not in repr(decrypted)


def test_cipher_supports_email_with_missing_optional_content(
    content_cipher,
    email_context,
    email_content,
):
    content = replace(
        email_content,
        subject=None,
        sender=None,
        body_text="",
        snippet="",
        label_ids=(),
    )

    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        content,
    )

    assert (
        decrypt_content(
            content_cipher,
            email_context,
            content,
            ciphertext,
        )
        == content
    )


@pytest.mark.parametrize(
    "field",
    [
        "user_id",
        "account_id",
        "message_id",
    ],
)
def test_cipher_rejects_incorrect_email_context(
    content_cipher,
    email_context,
    email_content,
    field,
):
    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        email_content,
    )

    context = {
        **email_context,
        "message_id": email_content.message_id,
    }

    context[field] = "different-message" if field == "message_id" else uuid4()

    with pytest.raises(GmailContentEncryptionError) as error:
        content_cipher.decrypt(
            **context,
            ciphertext=ciphertext,
        )

    assert email_content.subject not in str(error.value)
    assert email_content.body_text not in str(error.value)


def test_cipher_rejects_ciphertext_from_different_key(
    content_cipher,
    email_context,
    email_content,
):
    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        email_content,
    )

    another_cipher = create_gmail_content_cipher(SecretStr(Fernet.generate_key().decode("ascii")))

    with pytest.raises(GmailContentEncryptionError):
        decrypt_content(
            another_cipher,
            email_context,
            email_content,
            ciphertext,
        )


def test_cipher_rejects_tampered_ciphertext(
    content_cipher,
    email_context,
    email_content,
):
    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        email_content,
    )

    replacement = "A" if ciphertext[20] != "A" else "B"

    tampered = ciphertext[:20] + replacement + ciphertext[21:]

    with pytest.raises(GmailContentEncryptionError):
        decrypt_content(
            content_cipher,
            email_context,
            email_content,
            tampered,
        )


@pytest.mark.parametrize(
    "plaintext",
    [
        "not-json",
        "[]",
        "{}",
    ],
)
def test_cipher_rejects_unstructured_encrypted_payloads(
    content_cipher,
    underlying_cipher,
    email_context,
    email_content,
    plaintext,
):
    ciphertext = underlying_cipher.encrypt(SecretStr(plaintext))

    with pytest.raises(GmailContentEncryptionError):
        decrypt_content(
            content_cipher,
            email_context,
            email_content,
            ciphertext,
        )


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("version", "unsupported-version"),
        ("subject", 123),
        ("sender", []),
        ("body_text", None),
        ("body_truncated", "false"),
        ("label_ids", ["INBOX", 123]),
        ("received_at", "invalid-timestamp"),
        ("received_at", "2026-12-21T10:30:00"),
        ("unexpected_field", "unexpected-private-content"),
    ],
)
def test_cipher_rejects_invalid_encrypted_email_envelope(
    content_cipher,
    underlying_cipher,
    email_context,
    email_content,
    field,
    invalid_value,
):
    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        email_content,
    )

    payload = json.loads(underlying_cipher.decrypt(ciphertext).get_secret_value())

    payload[field] = invalid_value

    invalid_ciphertext = underlying_cipher.encrypt(SecretStr(json.dumps(payload)))

    with pytest.raises(GmailContentEncryptionError) as error:
        decrypt_content(
            content_cipher,
            email_context,
            email_content,
            invalid_ciphertext,
        )

    assert "unexpected-private-content" not in str(error.value)


def test_cipher_rejects_envelope_with_missing_version(
    content_cipher,
    underlying_cipher,
    email_context,
    email_content,
):
    ciphertext = encrypt_content(
        content_cipher,
        email_context,
        email_content,
    )

    payload = json.loads(underlying_cipher.decrypt(ciphertext).get_secret_value())

    payload.pop("version")

    invalid_ciphertext = underlying_cipher.encrypt(SecretStr(json.dumps(payload)))

    with pytest.raises(GmailContentEncryptionError):
        decrypt_content(
            content_cipher,
            email_context,
            email_content,
            invalid_ciphertext,
        )


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("message_id", ""),
        ("message_id", "x" * 256),
        ("thread_id", ""),
        ("thread_id", "x" * 256),
        ("body_text", "x" * (MAX_BODY_CHARACTERS + 1)),
        ("body_truncated", "true"),
        ("received_at", datetime(2026, 12, 21)),
    ],
)
def test_cipher_rejects_invalid_content_before_encryption(
    content_cipher,
    email_context,
    email_content,
    field,
    invalid_value,
):
    invalid_content = replace(
        email_content,
        **{field: invalid_value},
    )

    with pytest.raises(GmailContentEncryptionError):
        encrypt_content(
            content_cipher,
            email_context,
            invalid_content,
        )


def test_gmail_content_cipher_can_be_created_from_key():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    cipher = create_gmail_content_cipher(key)

    assert isinstance(cipher, GmailContentCipher)


@pytest.mark.parametrize(
    "key",
    [
        None,
        SecretStr("invalid-synthetic-key"),
    ],
)
def test_gmail_content_cipher_requires_valid_key(key):
    with pytest.raises(GmailContentEncryptionError):
        create_gmail_content_cipher(key)
