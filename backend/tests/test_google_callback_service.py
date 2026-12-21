import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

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
    PURPOSE_SCOPES,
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
from app.core.oauth_encryption import OAuthTokenCipher
from app.models import (
    ConnectedAccount,
    LoginIdentity,
    OAuthCredential,
    OAuthTransaction,
    User,
)
from app.repositories.oauth_credential import OAuthCredentialRepository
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


@pytest.fixture
def integration_context(callback_context):
    context = callback_context

    context.owner = complete_sign_in(
        context,
        start_sign_in(context),
    )

    context.integration_identity = GoogleIdentity(
        subject="integration-google-subject",
        email="integration@example.com",
        display_name="Integration Account",
    )

    context.identity_verifier.verify.return_value = context.integration_identity

    context.token_client.reset_mock()
    context.identity_verifier.reset_mock()

    return context


def start_integration(context, purpose):
    authorization = create_google_authorization_request(
        context.settings,
        purpose=purpose,
    )

    with context.session_factory() as session:
        repository = OAuthTransactionRepository(
            session,
            context.cipher,
        )

        repository.create(
            authorization,
            browser_session_id=BROWSER_SESSION_ID,
            initiating_user_id=context.owner.user_id,
        )

        session.commit()

    return authorization


def configure_integration_response(
    context,
    purpose,
    **overrides,
):
    values = {
        "granted_scopes": PURPOSE_SCOPES[purpose],
    }

    values.update(overrides)

    tokens = replace(context.tokens, **values)

    context.token_client.exchange_code.return_value = tokens

    return tokens


def complete_integration(context, authorization):
    return context.service.complete_callback(
        state=authorization.state,
        browser_session_id=BROWSER_SESSION_ID,
        code=AUTHORIZATION_CODE,
        initiating_user_id=context.owner.user_id,
    )


def read_oauth_credential(context, account_id):
    with context.session_factory() as session:
        return session.execute(
            select(OAuthCredential).where(OAuthCredential.connected_account_id == account_id)
        ).scalar_one()


@pytest.mark.parametrize(
    "purpose",
    [
        GoogleOAuthPurpose.GMAIL_READ,
        GoogleOAuthPurpose.GMAIL_SEND,
        GoogleOAuthPurpose.CALENDAR_EVENTS,
    ],
)
def test_callback_links_google_integration(
    integration_context,
    purpose,
):
    context = integration_context

    expected_scopes = PURPOSE_SCOPES[purpose]

    tokens = configure_integration_response(
        context,
        purpose,
        granted_scopes=(
            "openid",
            "https://www.googleapis.com/auth/userinfo.email",
            *expected_scopes[2:],
        ),
        refresh_token_expires_at=(datetime.now(UTC) + timedelta(days=7)),
    )

    authorization = start_integration(context, purpose)

    result = complete_integration(context, authorization)

    assert result.purpose == purpose
    assert result.user_id == context.owner.user_id
    assert result.is_new_user is False
    assert result.is_new_account is True
    assert not transaction_exists(context, authorization)

    with context.session_factory() as session:
        account = session.get(
            ConnectedAccount,
            result.connected_account_id,
        )

        assert account is not None
        assert account.user_id == context.owner.user_id
        assert account.provider == "google"

        assert account.provider_subject == context.integration_identity.subject

        assert (
            session.get(
                LoginIdentity,
                account.id,
            )
            is None
        )

    credential = read_oauth_credential(
        context,
        result.connected_account_id,
    )

    cipher = OAuthTokenCipher(context.cipher)

    assert credential.encrypted_access_token != tokens.access_token.get_secret_value()

    assert credential.encrypted_refresh_token != tokens.refresh_token.get_secret_value()

    assert (
        cipher.decrypt(
            user_id=result.user_id,
            account_id=result.connected_account_id,
            purpose="access",
            ciphertext=credential.encrypted_access_token,
        )
        == tokens.access_token
    )

    assert (
        cipher.decrypt(
            user_id=result.user_id,
            account_id=result.connected_account_id,
            purpose="refresh",
            ciphertext=credential.encrypted_refresh_token,
        )
        == tokens.refresh_token
    )

    assert credential.expires_at == tokens.expires_at

    assert credential.refresh_token_expires_at == tokens.refresh_token_expires_at

    assert set(credential.granted_scopes) == set(expected_scopes)

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 2
    assert count_records(context, LoginIdentity) == 1
    assert count_records(context, OAuthCredential) == 1


def test_callback_connects_existing_login_account(
    integration_context,
):
    context = integration_context

    context.identity_verifier.verify.return_value = context.identity

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(context, purpose)

    result = complete_integration(
        context,
        start_integration(context, purpose),
    )

    assert result.user_id == context.owner.user_id

    assert result.connected_account_id == context.owner.connected_account_id

    assert result.is_new_user is False
    assert result.is_new_account is False

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, LoginIdentity) == 1
    assert count_records(context, OAuthCredential) == 1


@pytest.mark.parametrize(
    "known_expiry",
    [True, False],
)
def test_callback_preserves_existing_refresh_token(
    integration_context,
    known_expiry,
):
    context = integration_context

    first_purpose = GoogleOAuthPurpose.GMAIL_READ

    first_tokens = configure_integration_response(
        context,
        first_purpose,
        refresh_token_expires_at=(datetime.now(UTC) + timedelta(days=7) if known_expiry else None),
    )

    first_result = complete_integration(
        context,
        start_integration(context, first_purpose),
    )

    second_purpose = GoogleOAuthPurpose.GMAIL_SEND

    second_tokens = configure_integration_response(
        context,
        second_purpose,
        access_token=SecretStr("updated-google-access-token"),
        refresh_token=None,
        refresh_token_expires_at=None,
    )

    second_result = complete_integration(
        context,
        start_integration(context, second_purpose),
    )

    assert second_result.is_new_account is False

    assert second_result.connected_account_id == first_result.connected_account_id

    credential = read_oauth_credential(
        context,
        second_result.connected_account_id,
    )

    cipher = OAuthTokenCipher(context.cipher)

    assert (
        cipher.decrypt(
            user_id=second_result.user_id,
            account_id=second_result.connected_account_id,
            purpose="access",
            ciphertext=credential.encrypted_access_token,
        )
        == second_tokens.access_token
    )

    assert (
        cipher.decrypt(
            user_id=second_result.user_id,
            account_id=second_result.connected_account_id,
            purpose="refresh",
            ciphertext=credential.encrypted_refresh_token,
        )
        == first_tokens.refresh_token
    )

    assert credential.refresh_token_expires_at == first_tokens.refresh_token_expires_at

    assert set(credential.granted_scopes) == set(PURPOSE_SCOPES[second_purpose])

    assert count_records(context, OAuthCredential) == 1


@pytest.mark.parametrize(
    "binding",
    ["missing", "different_user"],
)
def test_callback_rejects_incorrect_integration_user_binding(
    integration_context,
    binding,
):
    context = integration_context

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(context, purpose)

    authorization = start_integration(context, purpose)

    initiating_user_id = None if binding == "missing" else uuid4()

    with pytest.raises(GoogleOAuthCallbackError):
        context.service.complete_callback(
            state=authorization.state,
            browser_session_id=BROWSER_SESSION_ID,
            code=AUTHORIZATION_CODE,
            initiating_user_id=initiating_user_id,
        )

    assert transaction_exists(context, authorization)

    context.token_client.exchange_code.assert_not_called()
    context.identity_verifier.verify.assert_not_called()

    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, OAuthCredential) == 0


def test_callback_rejects_missing_integration_permission(
    integration_context,
):
    context = integration_context

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(
        context,
        purpose,
        granted_scopes=("openid", "email", "profile"),
    )

    authorization = start_integration(context, purpose)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_integration(context, authorization)

    assert not transaction_exists(context, authorization)

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, OAuthCredential) == 0


def test_callback_rejects_new_integration_without_refresh_token(
    integration_context,
):
    context = integration_context

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(
        context,
        purpose,
        refresh_token=None,
        refresh_token_expires_at=None,
    )

    authorization = start_integration(context, purpose)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_integration(context, authorization)

    assert not transaction_exists(context, authorization)

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, LoginIdentity) == 1
    assert count_records(context, OAuthCredential) == 0


def test_callback_rejects_expired_existing_refresh_token(
    integration_context,
):
    context = integration_context

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(context, purpose)

    first_result = complete_integration(
        context,
        start_integration(context, purpose),
    )

    with context.session_factory() as session:
        credential = session.execute(
            select(OAuthCredential).where(
                OAuthCredential.connected_account_id == first_result.connected_account_id
            )
        ).scalar_one()

        credential.refresh_token_expires_at = datetime.now(UTC) - timedelta(minutes=1)

        session.commit()

    configure_integration_response(
        context,
        purpose,
        refresh_token=None,
        refresh_token_expires_at=None,
    )

    authorization = start_integration(context, purpose)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_integration(context, authorization)

    assert not transaction_exists(context, authorization)
    assert count_records(context, OAuthCredential) == 1
    assert count_records(context, ConnectedAccount) == 2


def test_callback_rejects_existing_credential_without_refresh_token(
    integration_context,
):
    context = integration_context

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(context, purpose)

    first_result = complete_integration(
        context,
        start_integration(context, purpose),
    )

    with context.session_factory() as session:
        credential = session.execute(
            select(OAuthCredential).where(
                OAuthCredential.connected_account_id == first_result.connected_account_id
            )
        ).scalar_one()

        credential.encrypted_refresh_token = None
        credential.refresh_token_expires_at = None

        session.commit()

    configure_integration_response(
        context,
        purpose,
        refresh_token=None,
        refresh_token_expires_at=None,
    )

    authorization = start_integration(context, purpose)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_integration(context, authorization)

    assert not transaction_exists(context, authorization)
    assert count_records(context, OAuthCredential) == 1
    assert count_records(context, ConnectedAccount) == 2


def test_callback_rolls_back_account_when_credential_persistence_fails(
    integration_context,
    monkeypatch,
):
    context = integration_context

    purpose = GoogleOAuthPurpose.GMAIL_READ

    configure_integration_response(context, purpose)

    save = Mock(return_value=None)

    monkeypatch.setattr(
        OAuthCredentialRepository,
        "save",
        save,
    )

    authorization = start_integration(context, purpose)

    with pytest.raises(GoogleOAuthCallbackError):
        complete_integration(context, authorization)

    save.assert_called_once()

    assert not transaction_exists(context, authorization)

    assert count_records(context, User) == 1
    assert count_records(context, ConnectedAccount) == 1
    assert count_records(context, LoginIdentity) == 1
    assert count_records(context, OAuthCredential) == 0
