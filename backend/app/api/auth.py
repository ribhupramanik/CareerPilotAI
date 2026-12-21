import re
import secrets
from collections.abc import Callable
from datetime import datetime
from typing import Annotated
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.auth.google_oauth import (
    AUTHORIZATION_TTL,
    GoogleOAuthError,
    GoogleOAuthPurpose,
    create_google_authorization_request,
)
from app.core.config import Settings
from app.core.encryption import (
    TokenEncryptionError,
    create_token_cipher,
)
from app.repositories.auth_session import AuthSessionRepository
from app.repositories.oauth_transaction import (
    OAuthTransactionError,
    OAuthTransactionRepository,
)
from app.repositories.user import UserRepository

SESSION_COOKIE_NAME = "careerpilot_session"
PRODUCTION_SESSION_COOKIE_NAME = "__Host-careerpilot_session"

BROWSER_COOKIE_NAME = "careerpilot_oauth_browser"

PRODUCTION_BROWSER_COOKIE_NAME = "__Host-careerpilot_oauth_browser"

BROWSER_SESSION_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")

CSRF_HEADER_NAME = "X-CareerPilot-CSRF"

NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
}

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


class CurrentUser(BaseModel):
    id: UUID
    email: str
    display_name: str | None


class GoogleAuthorizationStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purpose: GoogleOAuthPurpose


class GoogleAuthorizationStartResponse(BaseModel):
    authorization_url: str
    expires_at: datetime


def session_cookie_name(settings: Settings) -> str:
    if settings.environment == "production":
        return PRODUCTION_SESSION_COOKIE_NAME

    return SESSION_COOKIE_NAME


def browser_cookie_name(settings: Settings) -> str:
    if settings.environment == "production":
        return PRODUCTION_BROWSER_COOKIE_NAME

    return BROWSER_COOKIE_NAME


def read_session_token(request: Request) -> str | None:
    return request.cookies.get(session_cookie_name(request.app.state.settings))


def read_browser_session_id(
    request: Request,
) -> str | None:
    browser_session_id = request.cookies.get(browser_cookie_name(request.app.state.settings))

    if browser_session_id is None or BROWSER_SESSION_PATTERN.fullmatch(browser_session_id) is None:
        return None

    return browser_session_id


def get_session_factory(
    request: Request,
) -> Callable[[], Session]:
    session_factory = request.app.state.session_factory

    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service unavailable",
            headers=NO_STORE_HEADERS,
        )

    return session_factory


def authentication_required() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
        headers=NO_STORE_HEADERS,
    )


def get_expected_origin(request: Request) -> str:
    settings = request.app.state.settings

    if settings.google_redirect_uri is not None:
        redirect_uri = urlsplit(settings.google_redirect_uri)

        return f"{redirect_uri.scheme}://{redirect_uri.netloc}"

    return f"{request.url.scheme}://{request.url.netloc}"


def require_csrf(request: Request) -> None:
    if request.headers.get(CSRF_HEADER_NAME) != "1" or request.headers.get(
        "Origin"
    ) != get_expected_origin(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid CSRF protection",
            headers=NO_STORE_HEADERS,
        )


def resolve_current_user(
    request: Request,
) -> CurrentUser | None:
    token = read_session_token(request)

    if token is None:
        return None

    session_factory = get_session_factory(request)

    with session_factory() as session:
        user_id = AuthSessionRepository(session).get_user_id(
            token=token,
        )

        if user_id is None:
            return None

        user = UserRepository(session).get_by_id(user_id)

        if user is None:
            return None

        return CurrentUser(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
        )


def get_current_user(request: Request) -> CurrentUser:
    current_user = resolve_current_user(request)

    if current_user is None:
        raise authentication_required()

    return current_user


@router.get(
    "/me",
    response_model=CurrentUser,
)
def me(
    response: Response,
    current_user: Annotated[
        CurrentUser,
        Depends(get_current_user),
    ],
) -> CurrentUser:
    response.headers["Cache-Control"] = "no-store"

    return current_user


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    dependencies=[Depends(require_csrf)],
)
def logout(request: Request) -> Response:
    settings = request.app.state.settings

    token = read_session_token(request)

    if token is not None:
        session_factory = get_session_factory(request)

        with session_factory() as session:
            AuthSessionRepository(session).revoke(
                token=token,
            )

            session.commit()

    response = Response(
        status_code=status.HTTP_204_NO_CONTENT,
        headers=NO_STORE_HEADERS,
    )

    response.delete_cookie(
        key=session_cookie_name(settings),
        path="/",
        secure=settings.environment == "production",
        httponly=True,
        samesite="lax",
    )

    return response


@router.post(
    "/google/start",
    response_model=GoogleAuthorizationStartResponse,
    dependencies=[Depends(require_csrf)],
)
def start_google_authorization(
    request: Request,
    response: Response,
    body: GoogleAuthorizationStartRequest,
) -> GoogleAuthorizationStartResponse:
    settings = request.app.state.settings

    if not settings.google_oauth_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth is not configured",
            headers=NO_STORE_HEADERS,
        )

    session_factory = get_session_factory(request)

    current_user = resolve_current_user(request)

    if body.purpose == GoogleOAuthPurpose.SIGN_IN:
        if current_user is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="User is already authenticated",
                headers=NO_STORE_HEADERS,
            )

        initiating_user_id = None

    else:
        if current_user is None:
            raise authentication_required()

        initiating_user_id = current_user.id

    browser_session_id = read_browser_session_id(request)

    if browser_session_id is None:
        browser_session_id = secrets.token_urlsafe(32)

    try:
        authorization = create_google_authorization_request(
            settings,
            purpose=body.purpose,
        )

        cipher = create_token_cipher(settings.token_encryption_key)

        with session_factory() as session:
            repository = OAuthTransactionRepository(
                session,
                cipher,
            )

            repository.create(
                authorization,
                browser_session_id=browser_session_id,
                initiating_user_id=initiating_user_id,
            )

            session.commit()

    except (
        GoogleOAuthError,
        OAuthTransactionError,
        TokenEncryptionError,
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to start Google authorization",
            headers=NO_STORE_HEADERS,
        ) from None

    response.headers["Cache-Control"] = "no-store"

    response.set_cookie(
        key=browser_cookie_name(settings),
        value=browser_session_id,
        max_age=int(AUTHORIZATION_TTL.total_seconds()),
        path="/",
        secure=settings.environment == "production",
        httponly=True,
        samesite="lax",
    )

    return GoogleAuthorizationStartResponse(
        authorization_url=(authorization.authorization_url),
        expires_at=authorization.expires_at,
    )
