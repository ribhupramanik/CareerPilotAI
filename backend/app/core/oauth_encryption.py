from typing import Literal
from uuid import UUID

from pydantic import SecretStr

from app.core.encryption import TokenCipher, TokenEncryptionError

TokenPurpose = Literal["access", "refresh"]


class OAuthTokenCipher:
    def __init__(self, cipher: TokenCipher) -> None:
        self._cipher = cipher

    @staticmethod
    def _build_prefix(
        *,
        user_id: UUID,
        account_id: UUID,
        purpose: TokenPurpose,
    ) -> str:
        if purpose not in {"access", "refresh"}:
            raise TokenEncryptionError("Invalid OAuth token purpose")

        return f"careerpilot-oauth:v1:{user_id}:{account_id}:{purpose}:"

    def encrypt(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        purpose: TokenPurpose,
        token: SecretStr,
    ) -> str:
        prefix = self._build_prefix(
            user_id=user_id,
            account_id=account_id,
            purpose=purpose,
        )

        plaintext = token.get_secret_value()

        if not plaintext:
            raise TokenEncryptionError("OAuth token must not be empty")

        payload = SecretStr(prefix + plaintext)

        return self._cipher.encrypt(payload)

    def decrypt(
        self,
        *,
        user_id: UUID,
        account_id: UUID,
        purpose: TokenPurpose,
        ciphertext: str,
    ) -> SecretStr:
        prefix = self._build_prefix(
            user_id=user_id,
            account_id=account_id,
            purpose=purpose,
        )

        payload = self._cipher.decrypt(ciphertext).get_secret_value()

        if not payload.startswith(prefix) or len(payload) == len(prefix):
            raise TokenEncryptionError("Unable to decrypt OAuth token")

        return SecretStr(payload[len(prefix) :])
