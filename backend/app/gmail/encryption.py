from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
)

from app.core.encryption import TokenCipher, TokenEncryptionError
from app.gmail.content import MAX_BODY_CHARACTERS, GmailEmailContent


class GmailContentEncryptionError(ValueError):
    pass


class _EmailContentEnvelope(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        hide_input_in_errors=True,
    )

    version: Literal["careerpilot-gmail-email-v1"]
    user_id: UUID
    account_id: UUID
    message_id: str = Field(min_length=1, max_length=255)
    thread_id: str = Field(min_length=1, max_length=255)
    received_at: AwareDatetime
    label_ids: tuple[str, ...]
    subject: str | None = Field(repr=False)
    sender: str | None = Field(repr=False)
    body_text: str = Field(
        max_length=MAX_BODY_CHARACTERS,
        repr=False,
    )
    snippet: str = Field(repr=False)
    body_truncated: bool


class GmailContentCipher:
    def __init__(self, cipher: TokenCipher) -> None:
        self._cipher = cipher

    def encrypt(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        content: GmailEmailContent,
    ) -> str:
        try:
            envelope = _EmailContentEnvelope(
                version="careerpilot-gmail-email-v1",
                user_id=user_id,
                account_id=account_id,
                message_id=content.message_id,
                thread_id=content.thread_id,
                received_at=content.received_at,
                label_ids=content.label_ids,
                subject=content.subject,
                sender=content.sender,
                body_text=content.body_text,
                snippet=content.snippet,
                body_truncated=content.body_truncated,
            )

            return self._cipher.encrypt(SecretStr(envelope.model_dump_json()))

        except (ValidationError, TokenEncryptionError):
            raise GmailContentEncryptionError("Unable to encrypt Gmail email content") from None

    def decrypt(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        message_id: str,
        ciphertext: str,
    ) -> GmailEmailContent:
        try:
            plaintext = self._cipher.decrypt(ciphertext)

            envelope = _EmailContentEnvelope.model_validate_json(plaintext.get_secret_value())

        except (TokenEncryptionError, ValidationError):
            raise GmailContentEncryptionError("Unable to decrypt Gmail email content") from None

        if (
            envelope.user_id != user_id
            or envelope.account_id != account_id
            or envelope.message_id != message_id
        ):
            raise GmailContentEncryptionError("Unable to decrypt Gmail email content")

        return GmailEmailContent(
            message_id=envelope.message_id,
            thread_id=envelope.thread_id,
            received_at=envelope.received_at,
            label_ids=envelope.label_ids,
            subject=envelope.subject,
            sender=envelope.sender,
            body_text=envelope.body_text,
            snippet=envelope.snippet,
            body_truncated=envelope.body_truncated,
        )


def create_gmail_content_cipher(
    key: SecretStr | None,
) -> GmailContentCipher:
    if key is None:
        raise GmailContentEncryptionError("Email encryption key is not configured")

    try:
        return GmailContentCipher(TokenCipher(key))

    except TokenEncryptionError:
        raise GmailContentEncryptionError("Invalid email encryption key") from None
