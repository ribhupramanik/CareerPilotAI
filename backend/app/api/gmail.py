from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError

from app.api.auth import (
    NO_STORE_HEADERS,
    CurrentUser,
    get_current_user,
    get_session_factory,
    require_csrf,
)
from app.auth.google_oauth import (
    IDENTITY_SCOPES,
    PURPOSE_SCOPES,
    GoogleOAuthPurpose,
)
from app.gmail.classification import EmailCategory
from app.gmail.encryption import (
    GmailContentEncryptionError,
    create_gmail_content_cipher,
)
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email import (
    GmailEmailCursor,
    GmailEmailRepository,
    GmailEmailReviewFilter,
)
from app.repositories.gmail_email_classification import (
    GmailEmailClassificationRepository,
)

SUPPORTED_INTEGRATION_PURPOSES = (
    GoogleOAuthPurpose.GMAIL_READ,
    GoogleOAuthPurpose.GMAIL_SEND,
    GoogleOAuthPurpose.CALENDAR_EVENTS,
)

router = APIRouter(
    prefix="/gmail",
    tags=["Gmail"],
)


class GmailClassificationReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewed_category: EmailCategory


class GmailAccountResponse(BaseModel):
    id: UUID
    email: str
    provider: Literal["google"]
    is_login_identity: bool
    granted_permissions: list[GoogleOAuthPurpose]


class GmailClassificationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    predicted_category: EmailCategory
    model_name: str
    prompt_version: str
    prompt_sha256: str
    review_status: Literal["pending", "reviewed"]
    classified_at: datetime
    reviewed_category: EmailCategory | None
    reviewed_at: datetime | None


class GmailEmailSummaryResponse(BaseModel):
    id: UUID
    received_at: datetime
    subject: str | None = Field(repr=False)
    sender: str | None = Field(repr=False)
    snippet: str = Field(repr=False)
    body_truncated: bool
    classification: GmailClassificationResponse | None


class GmailEmailCursorResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    received_at: datetime
    email_id: UUID


class GmailEmailListResponse(BaseModel):
    items: list[GmailEmailSummaryResponse]
    next_cursor: GmailEmailCursorResponse | None


class GmailEmailDetailResponse(BaseModel):
    id: UUID
    account_id: UUID
    received_at: datetime
    subject: str | None = Field(repr=False)
    sender: str | None = Field(repr=False)
    body_text: str = Field(repr=False)
    body_truncated: bool
    classification: GmailClassificationResponse | None


def gmail_email_service_unavailable() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Gmail email service unavailable",
        headers=NO_STORE_HEADERS,
    )


def gmail_email_not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Gmail email not found",
        headers=NO_STORE_HEADERS,
    )


def get_gmail_current_user(
    request: Request,
) -> CurrentUser:
    try:
        return get_current_user(request)

    except SQLAlchemyError:
        raise gmail_email_service_unavailable() from None


@router.get(
    "/accounts/{account_id}/emails/{email_id}",
    response_model=GmailEmailDetailResponse,
)
def get_email_detail(
    account_id: UUID,
    email_id: UUID,
    request: Request,
    response: Response,
    current_user: Annotated[
        CurrentUser,
        Depends(get_gmail_current_user),
    ],
) -> GmailEmailDetailResponse:
    settings = request.app.state.settings

    session_factory = get_session_factory(request)

    try:
        cipher = create_gmail_content_cipher(settings.email_encryption_key)

        with session_factory() as session:
            email = GmailEmailRepository(
                session,
                cipher,
            ).get_by_id(
                user_id=current_user.id,
                account_id=account_id,
                email_id=email_id,
            )

            if email is None:
                raise gmail_email_not_found()

            classification = GmailEmailClassificationRepository(session).get_by_email_id(
                user_id=current_user.id,
                account_id=account_id,
                email_id=email_id,
            )

    except (
        GmailContentEncryptionError,
        SQLAlchemyError,
    ):
        raise gmail_email_service_unavailable() from None

    response.headers["Cache-Control"] = "no-store"

    return GmailEmailDetailResponse(
        id=email.id,
        account_id=account_id,
        received_at=email.content.received_at,
        subject=email.content.subject,
        sender=email.content.sender,
        body_text=email.content.body_text,
        body_truncated=email.content.body_truncated,
        classification=(
            GmailClassificationResponse.model_validate(classification)
            if classification is not None
            else None
        ),
    )


@router.post(
    "/accounts/{account_id}/emails/{email_id}/review",
    response_model=GmailClassificationResponse,
    dependencies=[Depends(require_csrf)],
)
def review_email_classification(
    account_id: UUID,
    email_id: UUID,
    body: GmailClassificationReviewRequest,
    request: Request,
    response: Response,
    current_user: Annotated[
        CurrentUser,
        Depends(get_gmail_current_user),
    ],
) -> GmailClassificationResponse:
    session_factory = get_session_factory(request)

    try:
        with session_factory() as session:
            classification = GmailEmailClassificationRepository(session).review(
                user_id=current_user.id,
                account_id=account_id,
                email_id=email_id,
                reviewed_category=body.reviewed_category,
            )

            if classification is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Gmail email classification not found",
                    headers=NO_STORE_HEADERS,
                )

            result = GmailClassificationResponse.model_validate(classification)

            session.commit()

    except SQLAlchemyError:
        raise gmail_email_service_unavailable() from None

    response.headers["Cache-Control"] = "no-store"

    return result


@router.get(
    "/accounts",
    response_model=list[GmailAccountResponse],
)
def list_gmail_accounts(
    request: Request,
    response: Response,
    current_user: Annotated[
        CurrentUser,
        Depends(get_gmail_current_user),
    ],
) -> list[GmailAccountResponse]:
    session_factory = get_session_factory(request)

    try:
        with session_factory() as session:
            accounts = ConnectedAccountRepository(session).list_google_accounts(
                user_id=current_user.id,
            )

    except SQLAlchemyError:
        raise gmail_email_service_unavailable() from None

    response.headers["Cache-Control"] = "no-store"

    return [
        GmailAccountResponse(
            id=account.id,
            email=account.email,
            provider=account.provider,
            is_login_identity=account.is_login_identity,
            granted_permissions=[
                purpose
                for purpose in SUPPORTED_INTEGRATION_PURPOSES
                if set(PURPOSE_SCOPES[purpose])
                .difference(IDENTITY_SCOPES)
                .issubset(account.granted_scopes)
            ],
        )
        for account in accounts
    ]


@router.get(
    "/accounts/{account_id}/emails",
    response_model=GmailEmailListResponse,
)
def list_stored_gmail_emails(
    account_id: UUID,
    request: Request,
    response: Response,
    current_user: Annotated[
        CurrentUser,
        Depends(get_gmail_current_user),
    ],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    review_status: GmailEmailReviewFilter = "all",
    before_received_at: AwareDatetime | None = None,
    before_email_id: UUID | None = None,
) -> GmailEmailListResponse:
    if (before_received_at is None) != (before_email_id is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Both pagination cursor fields are required",
            headers=NO_STORE_HEADERS,
        )

    before = None

    if before_received_at is not None and before_email_id is not None:
        before = GmailEmailCursor(
            received_at=before_received_at,
            email_id=before_email_id,
        )

    settings = request.app.state.settings

    session_factory = get_session_factory(request)

    try:
        cipher = create_gmail_content_cipher(settings.email_encryption_key)

        with session_factory() as session:
            page = GmailEmailRepository(
                session,
                cipher,
            ).list_page(
                user_id=current_user.id,
                account_id=account_id,
                limit=limit,
                review_status=review_status,
                before=before,
            )

            if page is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Connected Gmail account not found",
                    headers=NO_STORE_HEADERS,
                )

    except (
        GmailContentEncryptionError,
        SQLAlchemyError,
    ):
        raise gmail_email_service_unavailable() from None

    response.headers["Cache-Control"] = "no-store"

    return GmailEmailListResponse(
        items=[
            GmailEmailSummaryResponse(
                id=item.email.id,
                received_at=item.email.content.received_at,
                subject=item.email.content.subject,
                sender=item.email.content.sender,
                snippet=item.email.content.snippet,
                body_truncated=item.email.content.body_truncated,
                classification=(
                    GmailClassificationResponse.model_validate(item.classification)
                    if item.classification is not None
                    else None
                ),
            )
            for item in page.items
        ],
        next_cursor=(
            GmailEmailCursorResponse.model_validate(page.next_cursor)
            if page.next_cursor is not None
            else None
        ),
    )
