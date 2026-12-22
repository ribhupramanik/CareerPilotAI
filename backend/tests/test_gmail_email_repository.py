from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr
from sqlalchemy import func, select

from app.core.encryption import TokenCipher
from app.gmail.content import GmailEmailContent
from app.gmail.encryption import (
    GmailContentCipher,
    GmailContentEncryptionError,
)
from app.models.gmail_email import GmailEmail
from app.repositories.connected_account import ConnectedAccountRepository
from app.repositories.gmail_email import GmailEmailRepository
from app.repositories.user import UserRepository


def _create_account(session, user_id=None):
    identifier = uuid4().hex

    if user_id is None:
        user = UserRepository(session).create(
            email=f"{identifier}@example.com",
            display_name="Test Candidate",
        )

        user_id = user.id

    account = ConnectedAccountRepository(session).create(
        user_id=user_id,
        provider="google",
        provider_subject=f"google-{identifier}",
        email=f"{identifier}@example.com",
    )

    return user_id, account.id


@pytest.fixture
def email_cipher():
    return GmailContentCipher(TokenCipher(SecretStr(Fernet.generate_key().decode("ascii"))))


@pytest.fixture
def repository(gmail_email_session, email_cipher):
    return GmailEmailRepository(
        gmail_email_session,
        email_cipher,
    )


@pytest.fixture
def owned_account(gmail_email_session):
    return _create_account(gmail_email_session)


@pytest.fixture
def email_content():
    return GmailEmailContent(
        message_id="gmail-message-001",
        thread_id="gmail-thread-001",
        received_at=datetime(2026, 12, 22, 8, 30, tzinfo=UTC),
        label_ids=("INBOX", "UNREAD"),
        subject="Interview invitation",
        sender="Recruitment Team <jobs@example.com>",
        body_text="Your technical interview has been scheduled.",
        snippet="Your technical interview",
        body_truncated=False,
    )


def test_repository_saves_encrypted_email(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    result = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert result is not None
    assert result.created is True

    row = gmail_email_session.get(
        GmailEmail,
        result.id,
    )

    assert row is not None
    assert row.connected_account_id == account_id
    assert row.gmail_message_id == email_content.message_id
    assert row.gmail_thread_id == email_content.thread_id
    assert row.received_at == email_content.received_at

    assert row.encrypted_content
    assert email_content.subject not in row.encrypted_content
    assert email_content.sender not in row.encrypted_content
    assert email_content.body_text not in row.encrypted_content
    assert email_content.snippet not in row.encrypted_content


def test_repository_retrieves_decrypted_email(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    saved = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert saved is not None

    gmail_email_session.expire_all()

    retrieved = repository.get_by_message_id(
        user_id=user_id,
        account_id=account_id,
        message_id=email_content.message_id,
    )

    assert retrieved is not None
    assert retrieved.id == saved.id
    assert retrieved.content == email_content


def test_repository_prevents_duplicate_email_storage(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    first = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert first is not None

    original_ciphertext = gmail_email_session.get(
        GmailEmail,
        first.id,
    ).encrypted_content

    changed_content = replace(
        email_content,
        subject="Changed subject",
        body_text="Changed email body",
    )

    second = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=changed_content,
    )

    assert second is not None
    assert second.id == first.id
    assert second.created is False

    count = gmail_email_session.scalar(
        select(func.count())
        .select_from(GmailEmail)
        .where(
            GmailEmail.connected_account_id == account_id,
            GmailEmail.gmail_message_id == email_content.message_id,
        )
    )

    assert count == 1

    gmail_email_session.expire_all()

    row = gmail_email_session.get(GmailEmail, first.id)

    assert row.encrypted_content == original_ciphertext

    retrieved = repository.get_by_message_id(
        user_id=user_id,
        account_id=account_id,
        message_id=email_content.message_id,
    )

    assert retrieved is not None
    assert retrieved.content == email_content


@pytest.mark.parametrize("same_user", [True, False])
def test_repository_allows_same_message_in_distinct_accounts(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
    same_user,
):
    first_user_id, first_account_id = owned_account

    second_user_id, second_account_id = _create_account(
        gmail_email_session,
        user_id=first_user_id if same_user else None,
    )

    first = repository.save(
        user_id=first_user_id,
        account_id=first_account_id,
        content=email_content,
    )

    second_content = replace(
        email_content,
        body_text="Second account email content",
    )

    second = repository.save(
        user_id=second_user_id,
        account_id=second_account_id,
        content=second_content,
    )

    assert first is not None
    assert second is not None
    assert first.created is True
    assert second.created is True
    assert first.id != second.id

    first_email = repository.get_by_message_id(
        user_id=first_user_id,
        account_id=first_account_id,
        message_id=email_content.message_id,
    )

    second_email = repository.get_by_message_id(
        user_id=second_user_id,
        account_id=second_account_id,
        message_id=email_content.message_id,
    )

    assert first_email is not None
    assert second_email is not None
    assert first_email.content == email_content
    assert second_email.content == second_content


@pytest.mark.parametrize(
    "binding",
    ["other_user", "unknown_user", "unknown_account"],
)
def test_repository_rejects_unauthorized_email_storage(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
    binding,
):
    user_id, account_id = owned_account

    if binding == "other_user":
        supplied_user_id, _ = _create_account(gmail_email_session)
        supplied_account_id = account_id

    elif binding == "unknown_user":
        supplied_user_id = uuid4()
        supplied_account_id = account_id

    else:
        supplied_user_id = user_id
        supplied_account_id = uuid4()

    result = repository.save(
        user_id=supplied_user_id,
        account_id=supplied_account_id,
        content=email_content,
    )

    assert result is None

    count = gmail_email_session.scalar(
        select(func.count())
        .select_from(GmailEmail)
        .where(
            GmailEmail.gmail_message_id == email_content.message_id,
            GmailEmail.connected_account_id.in_([account_id, supplied_account_id]),
        )
    )

    assert count == 0


@pytest.mark.parametrize(
    "binding",
    ["other_user", "unknown_user", "unknown_account"],
)
def test_repository_rejects_unauthorized_email_retrieval(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
    binding,
):
    user_id, account_id = owned_account

    saved = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert saved is not None

    if binding == "other_user":
        supplied_user_id, _ = _create_account(gmail_email_session)
        supplied_account_id = account_id

    elif binding == "unknown_user":
        supplied_user_id = uuid4()
        supplied_account_id = account_id

    else:
        supplied_user_id = user_id
        supplied_account_id = uuid4()

    retrieved = repository.get_by_message_id(
        user_id=supplied_user_id,
        account_id=supplied_account_id,
        message_id=email_content.message_id,
    )

    assert retrieved is None


def test_repository_returns_none_for_unknown_message(
    repository,
    owned_account,
):
    user_id, account_id = owned_account

    result = repository.get_by_message_id(
        user_id=user_id,
        account_id=account_id,
        message_id="unknown-message",
    )

    assert result is None


def test_repository_rejects_invalid_email_content(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    invalid_content = replace(
        email_content,
        message_id="",
    )

    with pytest.raises(GmailContentEncryptionError):
        repository.save(
            user_id=user_id,
            account_id=account_id,
            content=invalid_content,
        )

    count = gmail_email_session.scalar(
        select(func.count())
        .select_from(GmailEmail)
        .where(GmailEmail.connected_account_id == account_id)
    )

    assert count == 0


def test_repository_rejects_corrupted_ciphertext(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    saved = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert saved is not None

    row = gmail_email_session.get(GmailEmail, saved.id)
    row.encrypted_content = "corrupted-ciphertext"

    gmail_email_session.flush()

    with pytest.raises(GmailContentEncryptionError) as error:
        repository.get_by_message_id(
            user_id=user_id,
            account_id=account_id,
            message_id=email_content.message_id,
        )

    assert email_content.body_text not in str(error.value)


def test_repository_rejects_ciphertext_from_another_message(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    first = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    second = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=replace(
            email_content,
            message_id="gmail-message-002",
        ),
    )

    assert first is not None
    assert second is not None

    first_row = gmail_email_session.get(
        GmailEmail,
        first.id,
    )

    second_row = gmail_email_session.get(
        GmailEmail,
        second.id,
    )

    first_row.encrypted_content = second_row.encrypted_content

    gmail_email_session.flush()

    with pytest.raises(GmailContentEncryptionError):
        repository.get_by_message_id(
            user_id=user_id,
            account_id=account_id,
            message_id=email_content.message_id,
        )


@pytest.mark.parametrize(
    "field",
    ["gmail_thread_id", "received_at"],
)
def test_repository_rejects_mismatched_email_metadata(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
    field,
):
    user_id, account_id = owned_account

    saved = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert saved is not None

    row = gmail_email_session.get(GmailEmail, saved.id)

    if field == "gmail_thread_id":
        row.gmail_thread_id = "different-thread"

    else:
        row.received_at = email_content.received_at + timedelta(days=1)

    gmail_email_session.flush()

    with pytest.raises(GmailContentEncryptionError):
        repository.get_by_message_id(
            user_id=user_id,
            account_id=account_id,
            message_id=email_content.message_id,
        )


def test_repository_does_not_commit_email_storage(
    gmail_email_session,
    repository,
    owned_account,
    email_content,
):
    user_id, account_id = owned_account

    transaction = gmail_email_session.begin_nested()

    result = repository.save(
        user_id=user_id,
        account_id=account_id,
        content=email_content,
    )

    assert result is not None

    email_id = result.id

    assert (
        gmail_email_session.get(
            GmailEmail,
            email_id,
        )
        is not None
    )

    transaction.rollback()

    assert (
        gmail_email_session.get(
            GmailEmail,
            email_id,
        )
        is None
    )
