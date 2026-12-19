from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr


class TokenEncryptionError(ValueError):
    pass


class TokenCipher:
    def __init__(self, key: SecretStr) -> None:
        try:
            self._fernet = Fernet(key.get_secret_value().encode("ascii"))
        except ValueError:
            raise TokenEncryptionError("Invalid token encryption key") from None

    def encrypt(self, token: SecretStr) -> str:
        plaintext = token.get_secret_value()

        if not plaintext:
            raise TokenEncryptionError("OAuth token must not be empty")

        encrypted = self._fernet.encrypt(plaintext.encode("utf-8"))

        return encrypted.decode("ascii")

    def decrypt(self, ciphertext: str) -> SecretStr:
        try:
            plaintext = self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except (InvalidToken, UnicodeError):
            raise TokenEncryptionError("Unable to decrypt OAuth token") from None

        if not plaintext:
            raise TokenEncryptionError("Unable to decrypt OAuth token")

        return SecretStr(plaintext)


def create_token_cipher(key: SecretStr | None) -> TokenCipher:
    if key is None:
        raise TokenEncryptionError("Token encryption key is not configured")

    return TokenCipher(key)
