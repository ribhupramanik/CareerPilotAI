import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.auth.google_oauth import (
    GoogleAuthorizationRequest,
    GoogleOAuthPurpose,
)
from app.core.encryption import TokenCipher
from app.models.oauth_transaction import OAuthTransaction
from app.models.user import User
from app.repositories.oauth_transaction import (
    OAuthTransactionError,
    OAuthTransactionRepository,
)

BROWSER_SESSION_ID = "test-browser-session-identifier"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@pytest.fixture
def token_cipher():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    return TokenCipher(key)


@pytest.fixture
def repository(oauth_transaction_session, token_cipher):
    return OAuthTransactionRepository(
        oauth_transaction_session,
        token_cipher,
    )


@pytest.fixture
def authorization_request():
    return GoogleAuthorizationRequest(
        authorization_url="https://accounts.google.com/o/oauth2/v2/auth",
        state="test-oauth-state",
        nonce="test-oauth-nonce",
        code_verifier=SecretStr("v" * 64),
        purpose=GoogleOAuthPurpose.SIGN_IN,
        expires_at=datetime.now(UTC) + timedelta(minutes=9),
    )


@pytest.fixture
def transaction_owner(oauth_transaction_session):
    user = User(email="transaction-owner@example.com")

    oauth_transaction_session.add(user)
    oauth_transaction_session.flush()

    return user


def test_repository_persists_hashed_transaction_values(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = oauth_transaction_session.get(
        OAuthTransaction,
        digest(authorization_request.state),
    )

    assert stored is not None
    assert stored.state_digest == digest(authorization_request.state)
    assert stored.nonce_digest == digest(authorization_request.nonce)
    assert stored.browser_session_digest == digest(BROWSER_SESSION_ID)
    assert stored.purpose == "sign_in"
    assert stored.initiating_user_id is None
    assert stored.expires_at == authorization_request.expires_at


def test_repository_encrypts_verifier_with_transaction_context(
    repository,
    oauth_transaction_session,
    authorization_request,
    token_cipher,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = oauth_transaction_session.get(
        OAuthTransaction,
        digest(authorization_request.state),
    )

    verifier = authorization_request.code_verifier.get_secret_value()

    assert verifier not in stored.encrypted_code_verifier

    decrypted = token_cipher.decrypt(
        stored.encrypted_code_verifier,
    ).get_secret_value()

    payload = json.loads(decrypted)

    assert payload == {
        "version": 1,
        "state_digest": stored.state_digest,
        "browser_session_digest": stored.browser_session_digest,
        "nonce_digest": stored.nonce_digest,
        "purpose": "sign_in",
        "initiating_user_id": None,
        "expires_at": authorization_request.expires_at.isoformat(),
        "code_verifier": verifier,
    }


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_repository_creates_user_bound_integration_transactions(
    repository,
    oauth_transaction_session,
    authorization_request,
    transaction_owner,
    purpose,
):
    authorization = replace(
        authorization_request,
        purpose=purpose,
    )

    repository.create(
        authorization,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=transaction_owner.id,
    )

    stored = oauth_transaction_session.get(
        OAuthTransaction,
        digest(authorization.state),
    )

    assert stored is not None
    assert stored.purpose == purpose.value
    assert stored.initiating_user_id == transaction_owner.id


@pytest.mark.parametrize("browser_session_id", ["", "   "])
def test_repository_rejects_empty_browser_session_binding(
    repository,
    authorization_request,
    browser_session_id,
):
    with pytest.raises(OAuthTransactionError):
        repository.create(
            authorization_request,
            browser_session_id=browser_session_id,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state", ""),
        ("nonce", "   "),
        ("code_verifier", SecretStr("")),
        ("purpose", "unsupported"),
    ],
)
def test_repository_rejects_invalid_authorization_request(
    repository,
    authorization_request,
    field,
    value,
):
    authorization = replace(
        authorization_request,
        **{field: value},
    )

    with pytest.raises(OAuthTransactionError):
        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )


@pytest.mark.parametrize("expiry_type", ["expired", "naive", "excessive"])
def test_repository_rejects_invalid_transaction_expiry(
    repository,
    authorization_request,
    expiry_type,
):
    now = datetime.now(UTC)

    expiry_values = {
        "expired": now - timedelta(seconds=1),
        "naive": now.replace(tzinfo=None) + timedelta(minutes=5),
        "excessive": now + timedelta(minutes=30),
    }

    authorization = replace(
        authorization_request,
        expires_at=expiry_values[expiry_type],
    )

    with pytest.raises(OAuthTransactionError):
        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )


def test_repository_rejects_sign_in_with_authenticated_user_binding(
    repository,
    authorization_request,
    transaction_owner,
):
    with pytest.raises(OAuthTransactionError):
        repository.create(
            authorization_request,
            browser_session_id=BROWSER_SESSION_ID,
            initiating_user_id=transaction_owner.id,
        )


def test_repository_rejects_integration_without_authenticated_user_binding(
    repository,
    authorization_request,
):
    authorization = replace(
        authorization_request,
        purpose=GoogleOAuthPurpose.GMAIL_READ,
    )

    with pytest.raises(OAuthTransactionError):
        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )


def test_repository_does_not_overwrite_existing_transaction(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    duplicate = replace(
        authorization_request,
        nonce="different-nonce",
    )

    with pytest.raises(IntegrityError):
        with oauth_transaction_session.begin_nested():
            repository.create(
                duplicate,
                browser_session_id=BROWSER_SESSION_ID,
            )

    stored = oauth_transaction_session.get(
        OAuthTransaction,
        digest(authorization_request.state),
    )

    assert stored.nonce_digest == digest(authorization_request.nonce)

    count = oauth_transaction_session.scalar(select(func.count()).select_from(OAuthTransaction))

    assert count == 1


def test_repository_does_not_commit_transaction(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    oauth_transaction_session.rollback()

    stored = oauth_transaction_session.get(
        OAuthTransaction,
        digest(authorization_request.state),
    )

    assert stored is None


def test_repository_consumes_sign_in_transaction(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    consumed = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert consumed is not None
    assert consumed.purpose == GoogleOAuthPurpose.SIGN_IN
    assert consumed.nonce_digest == digest(authorization_request.nonce)
    assert consumed.code_verifier == authorization_request.code_verifier
    assert consumed.initiating_user_id is None
    assert consumed.expires_at == authorization_request.expires_at

    assert authorization_request.code_verifier.get_secret_value() not in repr(consumed)

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(authorization_request.state),
        )
        is None
    )


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_repository_consumes_authenticated_integration_transaction(
    repository,
    oauth_transaction_session,
    authorization_request,
    transaction_owner,
    purpose,
):
    authorization = replace(
        authorization_request,
        purpose=purpose,
    )

    repository.create(
        authorization,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=transaction_owner.id,
    )

    consumed = repository.consume(
        state=authorization.state,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=transaction_owner.id,
    )

    assert consumed is not None
    assert consumed.purpose == purpose
    assert consumed.initiating_user_id == transaction_owner.id
    assert consumed.code_verifier == authorization.code_verifier

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(authorization.state),
        )
        is None
    )


@pytest.mark.parametrize(
    ("state_override", "browser_session_id"),
    [
        ("unknown-state", BROWSER_SESSION_ID),
        ("", BROWSER_SESSION_ID),
        (None, "different-browser-session"),
        (None, ""),
    ],
)
def test_repository_rejects_invalid_state_or_browser_binding(
    repository,
    authorization_request,
    state_override,
    browser_session_id,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    state = authorization_request.state if state_override is None else state_override

    consumed = repository.consume(
        state=state,
        browser_session_id=browser_session_id,
    )

    assert consumed is None

    legitimate_consumption = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert legitimate_consumption is not None


@pytest.mark.parametrize("has_wrong_user", [False, True])
def test_repository_rejects_incorrect_integration_user_binding(
    repository,
    authorization_request,
    transaction_owner,
    has_wrong_user,
):
    authorization = replace(
        authorization_request,
        purpose=GoogleOAuthPurpose.GMAIL_READ,
    )

    repository.create(
        authorization,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=transaction_owner.id,
    )

    incorrect_user_id = uuid4() if has_wrong_user else None

    consumed = repository.consume(
        state=authorization.state,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=incorrect_user_id,
    )

    assert consumed is None

    legitimate_consumption = repository.consume(
        state=authorization.state,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=transaction_owner.id,
    )

    assert legitimate_consumption is not None


def test_repository_rejects_authenticated_binding_for_sign_in_consumption(
    repository,
    authorization_request,
    transaction_owner,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    consumed = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
        initiating_user_id=transaction_owner.id,
    )

    assert consumed is None

    legitimate_consumption = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert legitimate_consumption is not None


@pytest.mark.parametrize("seconds_after_expiry", [0, 1])
def test_repository_rejects_expired_transaction(
    repository,
    oauth_transaction_session,
    authorization_request,
    monkeypatch,
    seconds_after_expiry,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    verification_time = authorization_request.expires_at + timedelta(seconds=seconds_after_expiry)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return verification_time

    monkeypatch.setattr(
        "app.repositories.oauth_transaction.datetime",
        FrozenDatetime,
    )

    consumed = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert consumed is None

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(authorization_request.state),
        )
        is not None
    )


def test_repository_prevents_transaction_replay(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    first_consumption = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert first_consumption is not None

    oauth_transaction_session.commit()

    second_consumption = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert second_consumption is None


def test_repository_leaves_consumption_commit_to_service_layer(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    oauth_transaction_session.commit()

    consumed = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert consumed is not None

    oauth_transaction_session.rollback()

    restored = oauth_transaction_session.get(
        OAuthTransaction,
        digest(authorization_request.state),
    )

    assert restored is not None

    second_consumption = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert second_consumption is not None


def get_stored_transaction(session, authorization):
    transaction = session.get(
        OAuthTransaction,
        digest(authorization.state),
    )

    assert transaction is not None

    return transaction


def read_encrypted_payload(transaction, token_cipher):
    decrypted = token_cipher.decrypt(
        transaction.encrypted_code_verifier,
    )

    return json.loads(decrypted.get_secret_value())


def replace_encrypted_payload(transaction, token_cipher, payload):
    transaction.encrypted_code_verifier = token_cipher.encrypt(SecretStr(json.dumps(payload)))


def test_repository_rejects_corrupted_transaction_ciphertext(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = get_stored_transaction(
        oauth_transaction_session,
        authorization_request,
    )

    stored.encrypted_code_verifier = "corrupted-ciphertext"

    oauth_transaction_session.flush()

    with pytest.raises(
        OAuthTransactionError,
        match="Invalid encrypted OAuth transaction payload",
    ):
        repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )

    assert (
        get_stored_transaction(
            oauth_transaction_session,
            authorization_request,
        )
        is not None
    )


def test_repository_rejects_incorrect_transaction_encryption_key(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    incorrect_cipher = TokenCipher(SecretStr(Fernet.generate_key().decode("ascii")))

    incorrect_repository = OAuthTransactionRepository(
        oauth_transaction_session,
        incorrect_cipher,
    )

    with pytest.raises(
        OAuthTransactionError,
        match="Invalid encrypted OAuth transaction payload",
    ):
        incorrect_repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )

    consumed = repository.consume(
        state=authorization_request.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert consumed is not None


@pytest.mark.parametrize(
    "invalid_payload",
    [
        "not-valid-json",
        "[]",
        "null",
    ],
)
def test_repository_rejects_invalid_decrypted_payload(
    repository,
    oauth_transaction_session,
    authorization_request,
    token_cipher,
    invalid_payload,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = get_stored_transaction(
        oauth_transaction_session,
        authorization_request,
    )

    stored.encrypted_code_verifier = token_cipher.encrypt(SecretStr(invalid_payload))

    oauth_transaction_session.flush()

    with pytest.raises(
        OAuthTransactionError,
        match="Invalid encrypted OAuth transaction payload",
    ):
        repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )


@pytest.mark.parametrize(
    ("include_verifier", "verifier"),
    [
        (False, None),
        (True, None),
        (True, 42),
        (True, ""),
        (True, "   "),
    ],
)
def test_repository_rejects_invalid_encrypted_code_verifier(
    repository,
    oauth_transaction_session,
    authorization_request,
    token_cipher,
    include_verifier,
    verifier,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = get_stored_transaction(
        oauth_transaction_session,
        authorization_request,
    )

    payload = read_encrypted_payload(stored, token_cipher)

    if include_verifier:
        payload["code_verifier"] = verifier
    else:
        payload.pop("code_verifier")

    replace_encrypted_payload(
        stored,
        token_cipher,
        payload,
    )

    oauth_transaction_session.flush()

    with pytest.raises(
        OAuthTransactionError,
        match="Invalid encrypted OAuth transaction payload",
    ):
        repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("version", 2),
        ("version", True),
        ("state_digest", "d" * 64),
        ("browser_session_digest", "d" * 64),
        ("nonce_digest", "d" * 64),
        ("purpose", "gmail_read"),
        ("initiating_user_id", "00000000-0000-0000-0000-000000000001"),
        ("expires_at", "2099-01-01T00:00:00+00:00"),
        ("extra_field", "unexpected"),
    ],
)
def test_repository_rejects_modified_encrypted_transaction_context(
    repository,
    oauth_transaction_session,
    authorization_request,
    token_cipher,
    field,
    replacement,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = get_stored_transaction(
        oauth_transaction_session,
        authorization_request,
    )

    payload = read_encrypted_payload(stored, token_cipher)
    payload[field] = replacement

    replace_encrypted_payload(
        stored,
        token_cipher,
        payload,
    )

    oauth_transaction_session.flush()

    with pytest.raises(
        OAuthTransactionError,
        match="OAuth transaction context mismatch",
    ):
        repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )


@pytest.mark.parametrize(
    "field",
    [
        "nonce_digest",
        "expires_at",
    ],
)
def test_repository_detects_modified_database_transaction_context(
    repository,
    oauth_transaction_session,
    authorization_request,
    field,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    stored = get_stored_transaction(
        oauth_transaction_session,
        authorization_request,
    )

    replacements = {
        "nonce_digest": "f" * 64,
        "expires_at": authorization_request.expires_at - timedelta(minutes=1),
    }

    original_value = getattr(stored, field)
    replacement = replacements[field]

    oauth_transaction_session.execute(
        update(OAuthTransaction)
        .where(OAuthTransaction.state_digest == stored.state_digest)
        .values(**{field: replacement})
        .execution_options(synchronize_session=False)
    )

    assert getattr(stored, field) == original_value

    with pytest.raises(
        OAuthTransactionError,
        match="OAuth transaction context mismatch",
    ):
        repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )

    assert getattr(stored, field) == replacement


def test_repository_rejects_ciphertext_from_another_transaction(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    another_authorization = replace(
        authorization_request,
        state="another-oauth-state",
        nonce="another-oauth-nonce",
        code_verifier=SecretStr("w" * 64),
    )

    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    repository.create(
        another_authorization,
        browser_session_id=BROWSER_SESSION_ID,
    )

    first_transaction = get_stored_transaction(
        oauth_transaction_session,
        authorization_request,
    )

    second_transaction = get_stored_transaction(
        oauth_transaction_session,
        another_authorization,
    )

    first_transaction.encrypted_code_verifier = second_transaction.encrypted_code_verifier

    oauth_transaction_session.flush()

    with pytest.raises(
        OAuthTransactionError,
        match="OAuth transaction context mismatch",
    ):
        repository.consume(
            state=authorization_request.state,
            browser_session_id=BROWSER_SESSION_ID,
        )

    consumed = repository.consume(
        state=another_authorization.state,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert consumed is not None
    assert consumed.code_verifier == another_authorization.code_verifier


def freeze_repository_time(monkeypatch, verification_time):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return verification_time

    monkeypatch.setattr(
        "app.repositories.oauth_transaction.datetime",
        FrozenDatetime,
    )


def test_repository_deletes_only_expired_transactions(
    repository,
    oauth_transaction_session,
    authorization_request,
    monkeypatch,
):
    cutoff = authorization_request.expires_at - timedelta(minutes=4)

    expired = replace(
        authorization_request,
        state="expired-transaction",
        expires_at=cutoff - timedelta(seconds=1),
    )

    boundary = replace(
        authorization_request,
        state="boundary-transaction",
        expires_at=cutoff,
    )

    active = replace(
        authorization_request,
        state="active-transaction",
        expires_at=cutoff + timedelta(minutes=1),
    )

    for authorization in (expired, boundary, active):
        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )

    freeze_repository_time(monkeypatch, cutoff)

    deleted_count = repository.delete_expired()

    assert deleted_count == 2

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(expired.state),
        )
        is None
    )

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(boundary.state),
        )
        is None
    )

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(active.state),
        )
        is not None
    )


def test_repository_deletes_expired_transactions_in_bounded_batches(
    repository,
    oauth_transaction_session,
    authorization_request,
    monkeypatch,
):
    oldest = replace(
        authorization_request,
        state="oldest-transaction",
        expires_at=authorization_request.expires_at - timedelta(minutes=2),
    )

    middle = replace(
        authorization_request,
        state="middle-transaction",
        expires_at=authorization_request.expires_at - timedelta(minutes=1),
    )

    newest = replace(
        authorization_request,
        state="newest-transaction",
    )

    for authorization in (newest, oldest, middle):
        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )

    freeze_repository_time(
        monkeypatch,
        authorization_request.expires_at,
    )

    assert repository.delete_expired(limit=2) == 2

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(oldest.state),
        )
        is None
    )

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(middle.state),
        )
        is None
    )

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(newest.state),
        )
        is not None
    )

    assert repository.delete_expired(limit=2) == 1
    assert repository.delete_expired(limit=2) == 0


def test_repository_returns_zero_when_no_transactions_have_expired(
    repository,
    oauth_transaction_session,
    authorization_request,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    assert repository.delete_expired() == 0

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(authorization_request.state),
        )
        is not None
    )


@pytest.mark.parametrize(
    "invalid_limit",
    [
        0,
        -1,
        1001,
        True,
        1.5,
    ],
)
def test_repository_rejects_invalid_cleanup_batch_size(
    repository,
    invalid_limit,
):
    with pytest.raises(OAuthTransactionError):
        repository.delete_expired(limit=invalid_limit)


def test_repository_does_not_commit_expired_transaction_cleanup(
    repository,
    oauth_transaction_session,
    authorization_request,
    monkeypatch,
):
    repository.create(
        authorization_request,
        browser_session_id=BROWSER_SESSION_ID,
    )

    oauth_transaction_session.commit()

    freeze_repository_time(
        monkeypatch,
        authorization_request.expires_at,
    )

    assert repository.delete_expired() == 1

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(authorization_request.state),
        )
        is None
    )

    oauth_transaction_session.rollback()

    assert (
        oauth_transaction_session.get(
            OAuthTransaction,
            digest(authorization_request.state),
        )
        is not None
    )
