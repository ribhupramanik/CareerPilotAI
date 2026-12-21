from collections.abc import Callable
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    status,
)
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.repositories.auth_session import AuthSessionRepository
from app.repositories.user import UserRepository

SESSION_COOKIE_NAME = "careerpilot_session"
PRODUCTION_SESSION_COOKIE_NAME = "__Host-careerpilot_session"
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


def session_cookie_name(settings: Settings) -> str:
    if settings.environment == "production":
        return PRODUCTION_SESSION_COOKIE_NAME

    return SESSION_COOKIE_NAME


def read_session_token(request: Request) -> str | None:
    return request.cookies.get(session_cookie_name(request.app.state.settings))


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


def require_csrf(request: Request) -> None:
    expected_origin = f"{request.url.scheme}://{request.url.netloc}"

    if (
        request.headers.get(CSRF_HEADER_NAME) != "1"
        or request.headers.get("Origin") != expected_origin
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid CSRF protection",
            headers=NO_STORE_HEADERS,
        )


def get_current_user(request: Request) -> CurrentUser:
    token = read_session_token(request)

    if token is None:
        raise authentication_required()

    session_factory = get_session_factory(request)

    with session_factory() as session:
        user_id = AuthSessionRepository(session).get_user_id(
            token=token,
        )

        if user_id is None:
            raise authentication_required()

        user = UserRepository(session).get_by_id(user_id)

        if user is None:
            raise authentication_required()

        return CurrentUser(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
        )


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
