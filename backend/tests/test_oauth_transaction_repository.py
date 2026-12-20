import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import func, select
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
