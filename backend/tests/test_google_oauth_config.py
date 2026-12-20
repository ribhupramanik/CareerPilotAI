import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError

from app.core.config import Settings

GOOGLE_CLIENT_ID = "synthetic.apps.googleusercontent.com"
GOOGLE_CLIENT_SECRET = "synthetic-google-client-secret"


@pytest.fixture(autouse=True)
def clear_google_environment(monkeypatch):
    variables = [
        "CAREERPILOT_GOOGLE_CLIENT_ID",
        "CAREERPILOT_GOOGLE_CLIENT_SECRET",
        "CAREERPILOT_GOOGLE_REDIRECT_URI",
        "CAREERPILOT_TOKEN_ENCRYPTION_KEY",
    ]

    for variable in variables:
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def configured_values():
    return {
        "environment": "development",
        "google_client_id": GOOGLE_CLIENT_ID,
        "google_client_secret": SecretStr(GOOGLE_CLIENT_SECRET),
        "google_redirect_uri": ("http://127.0.0.1:8000/auth/google/callback"),
        "token_encryption_key": SecretStr(Fernet.generate_key().decode("ascii")),
    }


def test_google_oauth_is_disabled_by_default():
    settings = Settings(_env_file=None)

    assert settings.google_client_id is None
    assert settings.google_client_secret is None
    assert settings.google_redirect_uri is None

    assert settings.google_oauth_enabled is False


def test_empty_google_environment_values_disable_oauth(
    monkeypatch,
):
    monkeypatch.setenv(
        "CAREERPILOT_GOOGLE_CLIENT_ID",
        "",
    )

    monkeypatch.setenv(
        "CAREERPILOT_GOOGLE_CLIENT_SECRET",
        "",
    )

    monkeypatch.setenv(
        "CAREERPILOT_GOOGLE_REDIRECT_URI",
        "",
    )

    settings = Settings(_env_file=None)

    assert settings.google_client_id is None
    assert settings.google_client_secret is None
    assert settings.google_redirect_uri is None

    assert settings.google_oauth_enabled is False


def test_google_oauth_configuration_loads_from_environment(
    monkeypatch,
):
    redirect_uri = "http://127.0.0.1:8000/auth/google/callback"

    monkeypatch.setenv(
        "CAREERPILOT_GOOGLE_CLIENT_ID",
        GOOGLE_CLIENT_ID,
    )

    monkeypatch.setenv(
        "CAREERPILOT_GOOGLE_CLIENT_SECRET",
        GOOGLE_CLIENT_SECRET,
    )

    monkeypatch.setenv(
        "CAREERPILOT_GOOGLE_REDIRECT_URI",
        redirect_uri,
    )

    monkeypatch.setenv(
        "CAREERPILOT_TOKEN_ENCRYPTION_KEY",
        Fernet.generate_key().decode("ascii"),
    )

    settings = Settings(
        _env_file=None,
        environment="development",
    )

    assert settings.google_oauth_enabled is True
    assert settings.google_client_id == GOOGLE_CLIENT_ID

    assert isinstance(
        settings.google_client_secret,
        SecretStr,
    )

    assert settings.google_client_secret.get_secret_value() == GOOGLE_CLIENT_SECRET

    assert settings.google_redirect_uri == redirect_uri

    assert GOOGLE_CLIENT_SECRET not in str(settings)
    assert GOOGLE_CLIENT_SECRET not in repr(settings)
    assert GOOGLE_CLIENT_SECRET not in settings.model_dump_json()


@pytest.mark.parametrize(
    ("environment", "redirect_uri"),
    [
        (
            "development",
            "http://127.0.0.1:8000/auth/google/callback",
        ),
        (
            "test",
            "http://localhost:8000/auth/google/callback",
        ),
    ],
)
def test_google_oauth_allows_local_http_redirects(
    configured_values,
    environment,
    redirect_uri,
):
    settings = Settings(
        _env_file=None,
        **(
            configured_values
            | {
                "environment": environment,
                "google_redirect_uri": redirect_uri,
            }
        ),
    )

    assert settings.google_oauth_enabled is True
    assert settings.google_redirect_uri == redirect_uri


def test_google_oauth_accepts_production_https_redirect(
    configured_values,
):
    redirect_uri = "https://careerpilot.example.com/auth/google/callback"

    settings = Settings(
        _env_file=None,
        **(
            configured_values
            | {
                "environment": "production",
                "google_redirect_uri": redirect_uri,
            }
        ),
    )

    assert settings.google_oauth_enabled is True
    assert settings.google_redirect_uri == redirect_uri


@pytest.mark.parametrize(
    "missing_field",
    [
        "google_client_id",
        "google_client_secret",
        "google_redirect_uri",
    ],
)
def test_google_oauth_rejects_partial_configuration(
    configured_values,
    missing_field,
):
    with pytest.raises(ValidationError) as exc:
        Settings(
            _env_file=None,
            **(configured_values | {missing_field: None}),
        )

    assert ("Google OAuth requires client ID, client secret and redirect URI") in str(exc.value)

    assert GOOGLE_CLIENT_SECRET not in str(exc.value)


def test_google_oauth_requires_encryption_key(
    configured_values,
):
    with pytest.raises(ValidationError) as exc:
        Settings(
            _env_file=None,
            **(configured_values | {"token_encryption_key": None}),
        )

    assert "Google OAuth requires a token encryption key" in (str(exc.value))


@pytest.mark.parametrize(
    "redirect_uri",
    [
        "http://example.com/auth/google/callback",
        "ftp://example.com/auth/google/callback",
        "not-a-valid-url",
        "https://user@example.com/auth/google/callback",
        "https://example.com/auth/google/callback?next=/",
        "https://example.com/auth/google/callback#fragment",
        "https://example.com/wrong-callback",
    ],
)
def test_google_oauth_rejects_invalid_redirect_uri(
    configured_values,
    redirect_uri,
):
    with pytest.raises(ValidationError) as exc:
        Settings(
            _env_file=None,
            **(configured_values | {"google_redirect_uri": redirect_uri}),
        )

    assert "Invalid Google OAuth redirect URI" in (str(exc.value))


def test_google_oauth_rejects_production_http_redirect(
    configured_values,
):
    with pytest.raises(ValidationError) as exc:
        Settings(
            _env_file=None,
            **(configured_values | {"environment": "production"}),
        )

    assert "Invalid Google OAuth redirect URI" in (str(exc.value))


def test_google_oauth_can_load_configuration_from_env_file(
    tmp_path,
):
    key = Fernet.generate_key().decode("ascii")

    env_file = tmp_path / ".env"

    env_file.write_text(
        f"CAREERPILOT_GOOGLE_CLIENT_ID={GOOGLE_CLIENT_ID}\n"
        f"CAREERPILOT_GOOGLE_CLIENT_SECRET={GOOGLE_CLIENT_SECRET}\n"
        "CAREERPILOT_GOOGLE_REDIRECT_URI="
        "http://127.0.0.1:8000/auth/google/callback\n"
        f"CAREERPILOT_TOKEN_ENCRYPTION_KEY={key}\n",
        encoding="utf-8",
    )

    settings = Settings(
        _env_file=env_file,
        environment="development",
    )

    assert settings.google_oauth_enabled is True

    assert settings.google_client_secret.get_secret_value() == (GOOGLE_CLIENT_SECRET)
