import base64

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.core.encryption import TokenCipher, TokenEncryptionError


@pytest.fixture
def encryption_key():
    return SecretStr(Fernet.generate_key().decode("ascii"))


@pytest.fixture
def cipher(encryption_key):
    return TokenCipher(encryption_key)


@pytest.mark.parametrize(
    "value",
    [
        "example-access-token",
        "example-refresh-token",
        "opaque-token-特殊文字",
    ],
)
def test_cipher_can_encrypt_and_decrypt_tokens(cipher, value):
    encrypted = cipher.encrypt(SecretStr(value))

    assert isinstance(encrypted, str)
    assert encrypted != value

    decrypted = cipher.decrypt(encrypted)

    assert isinstance(decrypted, SecretStr)
    assert decrypted.get_secret_value() == value
    assert value not in str(decrypted)
    assert value not in repr(decrypted)


def test_cipher_generates_distinct_ciphertext_for_same_token(cipher):
    token = SecretStr("example-token")

    first = cipher.encrypt(token)
    second = cipher.encrypt(token)

    assert first != second

    assert cipher.decrypt(first).get_secret_value() == (token.get_secret_value())

    assert cipher.decrypt(second).get_secret_value() == (token.get_secret_value())


@pytest.mark.parametrize(
    "invalid_key",
    [
        "",
        "invalid-key",
        "!!!",
        "invalid-key-特殊文字",
    ],
)
def test_cipher_rejects_invalid_encryption_key(invalid_key):
    with pytest.raises(TokenEncryptionError) as exc:
        TokenCipher(SecretStr(invalid_key))

    assert str(exc.value) == "Invalid token encryption key"


def test_cipher_cannot_decrypt_using_different_key(cipher):
    encrypted = cipher.encrypt(SecretStr("example-access-token"))

    another_key = SecretStr(Fernet.generate_key().decode("ascii"))

    another_cipher = TokenCipher(another_key)

    with pytest.raises(TokenEncryptionError) as exc:
        another_cipher.decrypt(encrypted)

    assert str(exc.value) == "Unable to decrypt OAuth token"


def test_cipher_rejects_tampered_ciphertext(cipher):
    encrypted = cipher.encrypt(SecretStr("example-access-token"))

    decoded = bytearray(base64.urlsafe_b64decode(encrypted))

    decoded[-1] ^= 1

    tampered = base64.urlsafe_b64encode(decoded).decode("ascii")

    with pytest.raises(TokenEncryptionError) as exc:
        cipher.decrypt(tampered)

    assert str(exc.value) == "Unable to decrypt OAuth token"


@pytest.mark.parametrize(
    "invalid_ciphertext",
    [
        "",
        "invalid-ciphertext",
        "invalid-特殊文字",
    ],
)
def test_cipher_rejects_malformed_ciphertext(
    cipher,
    invalid_ciphertext,
):
    with pytest.raises(TokenEncryptionError) as exc:
        cipher.decrypt(invalid_ciphertext)

    assert str(exc.value) == "Unable to decrypt OAuth token"


def test_cipher_rejects_empty_plaintext(cipher):
    with pytest.raises(TokenEncryptionError) as exc:
        cipher.encrypt(SecretStr(""))

    assert str(exc.value) == "OAuth token must not be empty"


@pytest.mark.parametrize(
    "invalid_payload",
    [
        b"\xff",
        b"",
    ],
)
def test_cipher_rejects_invalid_decrypted_payload(
    cipher,
    encryption_key,
    invalid_payload,
):
    fernet = Fernet(encryption_key.get_secret_value().encode("ascii"))

    encrypted = fernet.encrypt(invalid_payload).decode("ascii")

    with pytest.raises(TokenEncryptionError) as exc:
        cipher.decrypt(encrypted)

    assert str(exc.value) == "Unable to decrypt OAuth token"
