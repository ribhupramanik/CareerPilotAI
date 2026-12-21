import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import event, func, select
from sqlalchemy.orm import sessionmaker

from app.auth.google_callback_service import (
    GoogleOAuthCallbackError,
    GoogleOAuthCallbackService,
)
from app.auth.google_identity import (
    GoogleIdentity,
    GoogleIdentityVerificationError,
    GoogleIdentityVerifier,
)
from app.auth.google_oauth import (
    GoogleOAuthPurpose,
    create_google_authorization_request,
)
from app.auth.google_token_client import (
    GoogleTokenClient,
    GoogleTokenExchangeError,
    GoogleTokenResponse,
)
from app.core.config import Settings
from app.core.encryption import create_token_cipher
from app.models import (
    ConnectedAccount,
    LoginIdentity,
    OAuthCredential,
    OAuthTransaction,
    User,
)
from app.repositories.oauth_transaction import OAuthTransactionRepository

BROWSER_SESSION_ID = "test-google-callback-browser-session"
AUTHORIZATION_CODE = SecretStr("test-authorization-code")


@pytest.fixture
def callback_context(login_identity_connection):
    encryption_key = SecretStr(Fernet.generate_key().decode("ascii"))

    settings = Settings(
        _env_file=None,
        environment="test",
        google_client_id="test-google-client-id",
        google_client_secret=SecretStr("test-google-client-secret"),
        google_redirect_uri=("http://127.0.0.1:8000/auth/google/callback"),
        token_encryption_key=encryption_key,
    )

    session_factory = sessionmaker(
        bind=login_identity_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    cipher = create_token_cipher(encryption_key)

    tokens = GoogleTokenResponse(
        access_token=SecretStr("test-google-access-token"),
        refresh_token=SecretStr("test-google-refresh-token"),
        id_token=SecretStr("test-google-id-token"),
        token_type="Bearer",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        refresh_token_expires_at=None,
        granted_scopes=("openid", "email", "profile"),
    )

    identity = GoogleIdentity(
        subject="test-google-subject",
        email="candidate@example.com",
        display_name="Test Candidate",
    )

    token_client = Mock(spec=GoogleTokenClient)
    token_client.exchange_code.return_value = tokens

    identity_verifier = Mock(spec=GoogleIdentityVerifier)
    identity_verifier.verify.return_value = identity

    service = GoogleOAuthCallbackService(
        session_factory=session_factory,
        token_cipher=cipher,
        token_client=token_client,
        identity_verifier=identity_verifier,
    )

    return SimpleNamespace(
        settings=settings,
        session_factory=session_factory,
        cipher=cipher,
        tokens=tokens,
        identity=identity,
        token_client=token_client,
        identity_verifier=identity_verifier,
        service=service,
    )


def start_sign_in(context):
    authorization = create_google_authorization_request(
        context.settings,
        purpose=GoogleOAuthPurpose.SIGN_IN,
    )

    with context.session_factory() as session:
        repository = OAuthTransactionRepository(
            session,
            context.cipher,
        )

        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
        )

        session.commit()

    return authorization


def complete_sign_in(context, authorization):
    return context.service.complete_callback(
        state=authorization.state,
        browser_session_id=BROWSER_SESSION_ID,
        code=AUTHORIZATION_CODE,
    )


def transaction_exists(context, authorization):
    state_digest = hashlib.sha256(authorization.state.encode("utf-8")).hexdigest()

    with context.session_factory() as session:
        return (
            session.get(
                OAuthTransaction,
                state_digest,
            )
            is not None
        )


def count_records(context, model):
    with context.session_factory() as session:
        return session.scalar(select(func.count()).select_from(model))


def test_callback_registers_new_google_user(callback_context):
    context = callback_context
    authorization = start_sign_in(context)

    result = complete_sign_in(context, authorization)

    assert result.purpose == GoogleOAuthPurpose.SIGN_IN
    assert result.is_new_user is True

    with context.session_factory() as session:
        user = session.get(User, result.user_id)

        account = session.get(
            ConnectedAccount,
            result.connected_account_id,
        )

        login_identity = session.get(
            LoginIdentity,
            result.connected_account_id,
        )

        assert user is not None
        assert user.email == context.identity.email
        assert user.display_name == context.identity.display_name

        assert account is not None
        assert account.user_id == user.id
        assert account.provider == "google"
        assert account.provider_subject == context.identity.subject
        assert account.email == context.identity.email

        assert login_identity is not None

    assert count_records(context, OAuthCredential) == 0
    assert not transaction_exists(context, authorization)

    context.token_client.exchange_code.assert_called_once_with(
        code=AUTHORIZATION_CODE,
        code_verifier=authorization.code_verifier,
    )

    expected_nonce_digest = hashlib.sha256(authorization.nonce.encode("utf-8")).hexdigest()

    context.identity_verifier.verify.assert_called_once_with(
        id_token=context.tokens.id_token,
        expected_nonce_digest=expected_nonce_digest,
    )


def test_callback_recognizes_returning_google_user(
    callback_context,
):
    context = callback_context

    first_result = complete_sign_in(
        context,
        start_sign_in(context),
    )

    second_result = complete_sign_in(
        context,
        start_sign_in(context),
    )

    assert first_result.is_new_user is True
    assert second_result.is_new_user is False

    assert second_result.user_id == first_result.user_id

    assert second_result.connected_account_id == first_result.connected_account_id

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, LoginIdentity) == 1
    assert count_records(context, OAuthCredential) == 0


@pytest.mark.parametrize(
    "invalid_field",
    ["state", "browser_session_id"],
)
def test_callback_rejects_invalid_transaction_binding(
    callback_context,
    invalid_field,
):
    context = callback_context
    authorization = start_sign_in(context)

    arguments = {
        "state": authorization.state,
        "browser_session_id": BROWSER_SESSION_ID,
        "code": AUTHORIZATION_CODE,
    }

    arguments[invalid_field] = "incorrect-value"

    with pytest.raises(GoogleOAuthCallbackError):
        context.service.complete_callback(**arguments)

    assert transaction_exists(context, authorization)

    context.token_client.exchange_code.assert_not_called()
    context.identity_verifier.verify.assert_not_called()

    assert count_records(context, User) == 0


def test_callback_commits_transaction_before_token_exchange(
    callback_context,
):
    context = callback_context
    authorization = start_sign_in(context)

    commits = []

    def record_commit(session):
        if not session.in_nested_transaction():
            commits.append(session)

    event.listen(
        context.session_factory,
        "after_commit",
        record_commit,
    )

    def exchange_code(**kwargs):
        assert len(commits) == 1
        assert not transaction_exists(context, authorization)

        return context.tokens

    context.token_client.exchange_code.side_effect = exchange_code

    try:
        result = complete_sign_in(context, authorization)

        assert result.is_new_user is True
        assert len(commits) == 2
    finally:
        event.remove(
            context.session_factory,
            "after_commit",
            record_commit,
        )


def test_callback_prevents_transaction_replay(callback_context):
    context = callback_context
    authorization = start_sign_in(context)

    complete_sign_in(context, authorization)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_sign_in(context, authorization)

    context.token_client.exchange_code.assert_called_once()
    context.identity_verifier.verify.assert_called_once()

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, LoginIdentity) == 1


@pytest.mark.parametrize(
    "failure",
    ["token_exchange", "identity_verification", "scope_validation"],
)
def test_callback_rejects_failed_google_authorization(
    callback_context,
    failure,
):
    context = callback_context
    authorization = start_sign_in(context)

    if failure == "token_exchange":
        context.token_client.exchange_code.side_effect = GoogleTokenExchangeError(
            "sensitive-test-detail"
        )

    elif failure == "identity_verification":
        context.identity_verifier.verify.side_effect = GoogleIdentityVerificationError(
            "sensitive-test-detail"
        )

    else:
        context.token_client.exchange_code.return_value = replace(
            context.tokens,
            granted_scopes=("openid",),
        )

    with pytest.raises(GoogleOAuthCallbackError) as error:
        complete_sign_in(context, authorization)

    assert "sensitive-test-detail" not in str(error.value)

    assert not transaction_exists(context, authorization)

    assert count_records(context, User) == 0
    assert count_records(context, ConnectedAccount) == 0
    assert count_records(context, LoginIdentity) == 0
    assert count_records(context, OAuthCredential) == 0

    with pytest.raises(GoogleOAuthCallbackError):
        complete_sign_in(context, authorization)

    context.token_client.exchange_code.assert_called_once()


def test_callback_rejects_email_collision_between_google_identities(
    callback_context,
):
    context = callback_context

    complete_sign_in(
        context,
        start_sign_in(context),
    )

    context.identity_verifier.verify.return_value = replace(
        context.identity,
        subject="different-google-subject",
    )

    authorization = start_sign_in(context)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_sign_in(context, authorization)

    assert not transaction_exists(context, authorization)

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, LoginIdentity) == 1
    assert count_records(context, OAuthCredential) == 0


def test_callback_rejects_corrupted_oauth_transaction(
    callback_context,
):
    context = callback_context
    authorization = start_sign_in(context)

    state_digest = hashlib.sha256(authorization.state.encode("utf-8")).hexdigest()

    with context.session_factory() as session:
        transaction = session.get(
            OAuthTransaction,
            state_digest,
        )

        assert transaction is not None

        transaction.encrypted_code_verifier = "invalid-ciphertext"

        session.commit()

    with pytest.raises(
        GoogleOAuthCallbackError,
        match="Invalid or expired OAuth transaction",
    ):
        complete_sign_in(context, authorization)

    context.token_client.exchange_code.assert_not_called()
    context.identity_verifier.verify.assert_not_called()

    assert transaction_exists(context, authorization)
    assert count_records(context, User) == 0
    assert count_records(context, ConnectedAccount) == 0
    assert count_records(context, OAuthCredential) == 0
