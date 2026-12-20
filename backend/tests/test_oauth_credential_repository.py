from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from app.core.encryption import TokenCipher, TokenEncryptionError
from app.core.oauth_encryption import OAuthTokenCipher
from app.models import ConnectedAccount, OAuthCredential, User
from app.repositories.oauth_credential import OAuthCredentialRepository


@pytest.fixture
def oauth_cipher():
    key = SecretStr(Fernet.generate_key().decode("ascii"))

    return OAuthTokenCipher(TokenCipher(key))


@pytest.fixture
def repository(oauth_credential_session, oauth_cipher):
    return OAuthCredentialRepository(
        oauth_credential_session,
        oauth_cipher,
    )


@pytest.fixture
def account_pairs(oauth_credential_session):
    pairs = []

    for number in (1, 2):
        user = User(email=f"candidate-{number}@example.com")

        oauth_credential_session.add(user)
        oauth_credential_session.flush()

        account = ConnectedAccount(
            user_id=user.id,
            provider="google",
            provider_subject=f"account-{number}",
            email=f"candidate-{number}@example.com",
        )

        oauth_credential_session.add(account)
        oauth_credential_session.flush()

        pairs.append((user.id, account.id))

    oauth_credential_session.commit()

    return pairs


@pytest.fixture
def params(account_pairs):
    user_id, account_id = account_pairs[0]

    return {
        "user_id": user_id,
        "account_id": account_id,
        "access_token": SecretStr("synthetic-access-token"),
        "refresh_token": SecretStr("synthetic-refresh-token"),
        "expires_at": datetime(2030, 1, 1, tzinfo=UTC),
        "refresh_token_expires_at": datetime(2030, 2, 1, tzinfo=UTC),
        "granted_scopes": [
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/calendar.events",
        ],
    }


def get_credentials(repository, params):
    return repository.get_credentials(
        user_id=params["user_id"],
        account_id=params["account_id"],
    )


def test_repository_encrypts_and_retrieves_credentials(
    repository,
    oauth_credential_session,
    params,
):
    credential_id = repository.save(**params)

    assert isinstance(credential_id, UUID)

    oauth_credential_session.expunge_all()

    stored = oauth_credential_session.get(
        OAuthCredential,
        credential_id,
    )

    assert stored is not None

    assert stored.encrypted_access_token != (params["access_token"].get_secret_value())

    assert stored.encrypted_refresh_token != (params["refresh_token"].get_secret_value())

    credentials = get_credentials(repository, params)

    assert credentials is not None
    assert credentials.id == credential_id
    assert credentials.account_id == params["account_id"]

    assert credentials.access_token == params["access_token"]
    assert credentials.refresh_token == params["refresh_token"]

    assert credentials.expires_at == params["expires_at"]

    assert credentials.refresh_token_expires_at == (params["refresh_token_expires_at"])

    assert credentials.granted_scopes == tuple(params["granted_scopes"])

    assert "synthetic-access-token" not in repr(credentials)
    assert "synthetic-refresh-token" not in repr(credentials)


def test_repository_allows_missing_refresh_token(
    repository,
    params,
):
    credential_id = repository.save(
        **(
            params
            | {
                "refresh_token": None,
                "refresh_token_expires_at": None,
            }
        )
    )

    assert credential_id is not None

    credentials = get_credentials(repository, params)

    assert credentials is not None
    assert credentials.refresh_token is None
    assert credentials.refresh_token_expires_at is None


def test_repository_preserves_existing_refresh_token(
    repository,
    oauth_credential_session,
    params,
):
    credential_id = repository.save(**params)

    stored = oauth_credential_session.get(
        OAuthCredential,
        credential_id,
    )

    original_refresh_ciphertext = stored.encrypted_refresh_token

    updated_id = repository.save(
        **(
            params
            | {
                "access_token": SecretStr("replacement-access-token"),
                "refresh_token": None,
                "refresh_token_expires_at": None,
                "granted_scopes": ["updated-scope"],
                "expires_at": datetime(2030, 3, 1, tzinfo=UTC),
            }
        )
    )

    assert updated_id == credential_id

    oauth_credential_session.refresh(stored)

    assert stored.encrypted_refresh_token == (original_refresh_ciphertext)

    credentials = get_credentials(repository, params)

    assert credentials.access_token == SecretStr("replacement-access-token")

    assert credentials.refresh_token == params["refresh_token"]

    assert credentials.refresh_token_expires_at == (params["refresh_token_expires_at"])

    assert credentials.granted_scopes == ("updated-scope",)

    assert credentials.expires_at == datetime(2030, 3, 1, tzinfo=UTC)


def test_repository_replaces_refresh_token_and_expiry(
    repository,
    params,
):
    credential_id = repository.save(**params)

    updated_id = repository.save(
        **(
            params
            | {
                "refresh_token": SecretStr("replacement-refresh-token"),
                "refresh_token_expires_at": None,
            }
        )
    )

    assert updated_id == credential_id

    credentials = get_credentials(repository, params)

    assert credentials.refresh_token == SecretStr("replacement-refresh-token")

    assert credentials.refresh_token_expires_at is None


@pytest.mark.parametrize(
    "invalid_target",
    ["other_user", "missing_account"],
)
def test_repository_rejects_unauthorized_account_operations(
    repository,
    params,
    account_pairs,
    invalid_target,
):
    credential_id = repository.save(**params)

    unauthorized = params.copy()

    if invalid_target == "other_user":
        unauthorized["user_id"] = account_pairs[1][0]
    else:
        unauthorized["account_id"] = uuid4()

    unauthorized["access_token"] = SecretStr("unauthorized-replacement")

    assert repository.save(**unauthorized) is None

    assert (
        get_credentials(
            repository,
            unauthorized,
        )
        is None
    )

    assert (
        repository.delete(
            user_id=unauthorized["user_id"],
            account_id=unauthorized["account_id"],
        )
        is False
    )

    original = get_credentials(repository, params)

    assert original.id == credential_id
    assert original.access_token == params["access_token"]


def test_repository_handles_missing_credentials(
    repository,
    params,
):
    assert get_credentials(repository, params) is None

    assert (
        repository.delete(
            user_id=params["user_id"],
            account_id=params["account_id"],
        )
        is False
    )


def test_credential_creation_can_be_rolled_back(
    repository,
    oauth_credential_session,
    params,
):
    credential_id = repository.save(**params)

    assert credential_id is not None

    oauth_credential_session.rollback()

    assert get_credentials(repository, params) is None

    assert (
        oauth_credential_session.get(
            ConnectedAccount,
            params["account_id"],
        )
        is not None
    )


def test_credential_updates_and_deletion_can_be_rolled_back(
    repository,
    oauth_credential_session,
    params,
):
    repository.save(**params)

    oauth_credential_session.commit()

    repository.save(
        **(
            params
            | {
                "access_token": SecretStr("updated-access-token"),
            }
        )
    )

    assert get_credentials(
        repository,
        params,
    ).access_token == SecretStr("updated-access-token")

    oauth_credential_session.rollback()

    assert (
        get_credentials(
            repository,
            params,
        ).access_token
        == params["access_token"]
    )

    assert (
        repository.delete(
            user_id=params["user_id"],
            account_id=params["account_id"],
        )
        is True
    )

    assert get_credentials(repository, params) is None

    oauth_credential_session.rollback()

    assert get_credentials(repository, params) is not None


def test_repository_deletes_only_target_credentials(
    repository,
    oauth_credential_session,
    params,
    account_pairs,
):
    repository.save(**params)

    other_user_id, other_account_id = account_pairs[1]

    other_params = params | {
        "user_id": other_user_id,
        "account_id": other_account_id,
    }

    repository.save(**other_params)

    assert (
        repository.delete(
            user_id=params["user_id"],
            account_id=params["account_id"],
        )
        is True
    )

    assert get_credentials(repository, params) is None

    assert (
        get_credentials(
            repository,
            other_params,
        )
        is not None
    )

    assert (
        oauth_credential_session.get(
            ConnectedAccount,
            params["account_id"],
        )
        is not None
    )


@pytest.mark.parametrize(
    "substitution",
    ["different_account", "different_purpose"],
)
def test_repository_rejects_substituted_ciphertext(
    repository,
    oauth_credential_session,
    params,
    account_pairs,
    substitution,
):
    credential_id = repository.save(**params)

    stored = oauth_credential_session.get(
        OAuthCredential,
        credential_id,
    )

    if substitution == "different_account":
        other_user_id, other_account_id = account_pairs[1]

        other_id = repository.save(
            **(
                params
                | {
                    "user_id": other_user_id,
                    "account_id": other_account_id,
                }
            )
        )

        other = oauth_credential_session.get(
            OAuthCredential,
            other_id,
        )

        stored.encrypted_access_token = other.encrypted_access_token
    else:
        stored.encrypted_access_token = stored.encrypted_refresh_token

    oauth_credential_session.flush()

    with pytest.raises(
        TokenEncryptionError,
        match="Unable to decrypt OAuth token",
    ):
        get_credentials(repository, params)


@pytest.mark.parametrize(
    ("overrides", "error_type", "error_message"),
    [
        (
            {"expires_at": datetime(2030, 1, 1)},
            ValueError,
            "Access token expiry must be timezone-aware",
        ),
        (
            {"refresh_token_expires_at": datetime(2030, 2, 1)},
            ValueError,
            "Refresh token expiry must be timezone-aware",
        ),
        (
            {"refresh_token": None},
            ValueError,
            "Refresh token expiry requires a refresh token",
        ),
        (
            {"access_token": SecretStr("")},
            TokenEncryptionError,
            "OAuth token must not be empty",
        ),
        (
            {"refresh_token": SecretStr("")},
            TokenEncryptionError,
            "OAuth token must not be empty",
        ),
    ],
)
def test_repository_rejects_invalid_credential_updates(
    repository,
    params,
    overrides,
    error_type,
    error_message,
):
    repository.save(**params)

    with pytest.raises(
        error_type,
        match=error_message,
    ):
        repository.save(**(params | overrides))

    original = get_credentials(repository, params)

    assert original.access_token == params["access_token"]
    assert original.refresh_token == params["refresh_token"]
    assert original.expires_at == params["expires_at"]
