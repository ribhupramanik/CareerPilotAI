import pytest

from app.auth.google_oauth import GoogleOAuthPurpose
from app.auth.google_scopes import (
    GoogleScopeError,
    normalize_google_scopes,
    validate_google_scopes,
)

GMAIL_READ = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_SEND = "https://www.googleapis.com/auth/gmail.send"
CALENDAR_EVENTS = "https://www.googleapis.com/auth/calendar.events"

EMAIL_ALIAS = "https://www.googleapis.com/auth/userinfo.email"
PROFILE_ALIAS = "https://www.googleapis.com/auth/userinfo.profile"


@pytest.mark.parametrize("container_type", [tuple, list])
def test_normalize_google_scopes_resolves_aliases_and_duplicates(
    container_type,
):
    scopes = container_type(
        [
            "openid",
            EMAIL_ALIAS,
            "email",
            PROFILE_ALIAS,
            "profile",
            GMAIL_READ,
            GMAIL_READ,
            "custom-scope",
        ]
    )

    result = normalize_google_scopes(scopes)

    assert result == (
        "openid",
        "email",
        "profile",
        GMAIL_READ,
        "custom-scope",
    )


@pytest.mark.parametrize(
    "invalid_scopes",
    [
        None,
        "openid email",
        b"openid email",
        {"openid", "email"},
        42,
    ],
)
def test_normalize_google_scopes_rejects_invalid_scope_containers(
    invalid_scopes,
):
    with pytest.raises(GoogleScopeError):
        normalize_google_scopes(invalid_scopes)


@pytest.mark.parametrize(
    "invalid_scope",
    [
        None,
        42,
        "",
        "   ",
        "openid email",
        " openid",
        "scope\t",
        'invalid"scope',
        "invalid\\scope",
        "café",
    ],
)
def test_normalize_google_scopes_rejects_invalid_scope_values(
    invalid_scope,
):
    with pytest.raises(GoogleScopeError):
        normalize_google_scopes(
            (
                "openid",
                "email",
                invalid_scope,
            )
        )


@pytest.mark.parametrize(
    ("purpose", "granted_scopes"),
    [
        (
            GoogleOAuthPurpose.SIGN_IN,
            ("openid", "email"),
        ),
        (
            "sign_in",
            ("openid", "email", "profile"),
        ),
        (
            GoogleOAuthPurpose.GMAIL_READ,
            ("openid", "email", GMAIL_READ),
        ),
        (
            GoogleOAuthPurpose.GMAIL_SEND,
            ("openid", "email", GMAIL_SEND),
        ),
        (
            GoogleOAuthPurpose.CALENDAR_EVENTS,
            ("openid", "email", CALENDAR_EVENTS),
        ),
    ],
)
def test_validate_google_scopes_accepts_required_permissions(
    purpose,
    granted_scopes,
):
    result = validate_google_scopes(
        purpose=purpose,
        granted_scopes=granted_scopes,
    )

    assert result == granted_scopes


def test_validate_google_scopes_accepts_aliases_and_incremental_permissions():
    result = validate_google_scopes(
        purpose=GoogleOAuthPurpose.GMAIL_SEND,
        granted_scopes=(
            "openid",
            EMAIL_ALIAS,
            PROFILE_ALIAS,
            GMAIL_READ,
            GMAIL_SEND,
            CALENDAR_EVENTS,
            "additional-granted-scope",
        ),
    )

    assert result == (
        "openid",
        "email",
        "profile",
        GMAIL_READ,
        GMAIL_SEND,
        CALENDAR_EVENTS,
        "additional-granted-scope",
    )


@pytest.mark.parametrize(
    ("purpose", "granted_scopes"),
    [
        (
            GoogleOAuthPurpose.SIGN_IN,
            (),
        ),
        (
            GoogleOAuthPurpose.SIGN_IN,
            ("email",),
        ),
        (
            GoogleOAuthPurpose.SIGN_IN,
            ("openid",),
        ),
        (
            GoogleOAuthPurpose.SIGN_IN,
            ("OPENID", "email"),
        ),
        (
            GoogleOAuthPurpose.GMAIL_READ,
            ("openid", "email", GMAIL_SEND),
        ),
        (
            GoogleOAuthPurpose.GMAIL_READ,
            (
                "openid",
                "email",
                "https://www.googleapis.com/auth/gmail.modify",
            ),
        ),
        (
            GoogleOAuthPurpose.GMAIL_SEND,
            ("openid", "email", GMAIL_READ),
        ),
        (
            GoogleOAuthPurpose.GMAIL_SEND,
            (
                "openid",
                "email",
                "https://mail.google.com/",
            ),
        ),
        (
            GoogleOAuthPurpose.CALENDAR_EVENTS,
            (
                "openid",
                "email",
                "https://www.googleapis.com/auth/calendar.events.readonly",
            ),
        ),
        (
            GoogleOAuthPurpose.CALENDAR_EVENTS,
            (
                "openid",
                "email",
                "https://www.googleapis.com/auth/calendar",
            ),
        ),
    ],
)
def test_validate_google_scopes_rejects_missing_required_permissions(
    purpose,
    granted_scopes,
):
    with pytest.raises(GoogleScopeError):
        validate_google_scopes(
            purpose=purpose,
            granted_scopes=granted_scopes,
        )


@pytest.mark.parametrize(
    "invalid_purpose",
    [
        "",
        "gmail_modify",
        None,
    ],
)
def test_validate_google_scopes_rejects_unsupported_purpose(
    invalid_purpose,
):
    with pytest.raises(GoogleScopeError):
        validate_google_scopes(
            purpose=invalid_purpose,
            granted_scopes=(
                "openid",
                "email",
                GMAIL_READ,
                GMAIL_SEND,
                CALENDAR_EVENTS,
            ),
        )
