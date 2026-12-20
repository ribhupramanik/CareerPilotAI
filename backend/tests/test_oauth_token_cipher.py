from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.core.encryption import TokenCipher, TokenEncryptionError
from app.core.oauth_encryption import OAuthTokenCipher


@pytest.fixture
def underlying_cipher():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    return TokenCipher(key)


@pytest.fixture
def oauth_cipher(underlying_cipher):
    return OAuthTokenCipher(underlying_cipher)


@pytest.fixture
def token_context():
    return {
        "user_id": uuid4(),
        "account_id": uuid4(),
        "purpose": "access",
    }


@pytest.mark.parametrize("purpose", ["access", "refresh"])
def test_oauth_cipher_encrypts_and_decrypts_bound_token(
    oauth_cipher,
    token_context,
    purpose,
):
    context = token_context | {"purpose": purpose}
    token = SecretStr("synthetic-oauth-token")

    encrypted = oauth_cipher.encrypt(
        **context,
        token=token,
    )

    assert isinstance(encrypted, str)
    assert encrypted != token.get_secret_value()

    decrypted = oauth_cipher.decrypt(
        **context,
        ciphertext=encrypted,
    )

    assert isinstance(decrypted, SecretStr)

    assert decrypted.get_secret_value() == (token.get_secret_value())

    assert token.get_secret_value() not in repr(decrypted)


@pytest.mark.parametrize(
    "mismatched_field",
    ["user_id", "account_id", "purpose"],
)
def test_oauth_cipher_rejects_mismatched_context(
    oauth_cipher,
    token_context,
    mismatched_field,
):
    encrypted = oauth_cipher.encrypt(
        **token_context,
        token=SecretStr("synthetic-oauth-token"),
    )

    wrong_context = token_context.copy()

    wrong_context[mismatched_field] = "refresh" if mismatched_field == "purpose" else uuid4()

    with pytest.raises(TokenEncryptionError) as exc:
        oauth_cipher.decrypt(
            **wrong_context,
            ciphertext=encrypted,
        )

    assert str(exc.value) == "Unable to decrypt OAuth token"


def test_oauth_cipher_rejects_unbound_ciphertext(
    oauth_cipher,
    underlying_cipher,
    token_context,
):
    encrypted = underlying_cipher.encrypt(SecretStr("unbound-oauth-token"))

    with pytest.raises(TokenEncryptionError) as exc:
        oauth_cipher.decrypt(
            **token_context,
            ciphertext=encrypted,
        )

    assert str(exc.value) == "Unable to decrypt OAuth token"


def test_oauth_cipher_rejects_empty_token(
    oauth_cipher,
    token_context,
):
    with pytest.raises(TokenEncryptionError) as exc:
        oauth_cipher.encrypt(
            **token_context,
            token=SecretStr(""),
        )

    assert str(exc.value) == "OAuth token must not be empty"


def test_oauth_cipher_rejects_bound_payload_without_token(
    oauth_cipher,
    underlying_cipher,
    token_context,
):
    plaintext = "synthetic-oauth-token"

    encrypted = oauth_cipher.encrypt(
        **token_context,
        token=SecretStr(plaintext),
    )

    payload = underlying_cipher.decrypt(encrypted).get_secret_value()

    empty_payload = payload.removesuffix(plaintext)

    encrypted_empty_payload = underlying_cipher.encrypt(SecretStr(empty_payload))

    with pytest.raises(TokenEncryptionError) as exc:
        oauth_cipher.decrypt(
            **token_context,
            ciphertext=encrypted_empty_payload,
        )

    assert str(exc.value) == "Unable to decrypt OAuth token"


def test_oauth_cipher_rejects_invalid_encryption_purpose(
    oauth_cipher,
    token_context,
):
    context = token_context | {"purpose": "invalid"}

    with pytest.raises(TokenEncryptionError) as exc:
        oauth_cipher.encrypt(
            **context,
            token=SecretStr("synthetic-oauth-token"),
        )

    assert str(exc.value) == "Invalid OAuth token purpose"


def test_oauth_cipher_rejects_invalid_decryption_purpose(
    oauth_cipher,
    token_context,
):
    encrypted = oauth_cipher.encrypt(
        **token_context,
        token=SecretStr("synthetic-oauth-token"),
    )

    context = token_context | {"purpose": "invalid"}

    with pytest.raises(TokenEncryptionError) as exc:
        oauth_cipher.decrypt(
            **context,
            ciphertext=encrypted,
        )

    assert str(exc.value) == "Invalid OAuth token purpose"


def test_oauth_cipher_rejects_ciphertext_from_different_key(
    oauth_cipher,
    token_context,
):
    encrypted = oauth_cipher.encrypt(
        **token_context,
        token=SecretStr("synthetic-oauth-token"),
    )

    another_key = SecretStr(Fernet.generate_key().decode("ascii"))

    another_cipher = OAuthTokenCipher(TokenCipher(another_key))

    with pytest.raises(TokenEncryptionError) as exc:
        another_cipher.decrypt(
            **token_context,
            ciphertext=encrypted,
        )

    assert str(exc.value) == "Unable to decrypt OAuth token"
