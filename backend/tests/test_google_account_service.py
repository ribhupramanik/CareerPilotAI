from dataclasses import replace
from uuid import uuid4

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.exc import IntegrityError

from app.auth.google_account_service import (
    GoogleAccountError,
    GoogleAccountService,
)
from app.auth.google_identity import GoogleIdentity
from app.models.connected_account import ConnectedAccount
from app.models.login_identity import LoginIdentity
from app.models.oauth_credential import OAuthCredential
from app.models.user import User


@pytest.fixture
def service(login_identity_session):
    return GoogleAccountService(login_identity_session)


@pytest.fixture
def google_identity():
    return GoogleIdentity(
        subject="google-auth-test-subject",
        email="candidate@example.com",
        display_name="Test Candidate",
    )


def count_records(session, model):
    return session.scalar(select(func.count()).select_from(model))


@pytest.mark.parametrize(
    "display_name",
    [
        "Test Candidate",
        None,
    ],
)
def test_service_registers_new_google_user(
    service,
    login_identity_session,
    google_identity,
    display_name,
):
    session = login_identity_session

    identity = replace(
        google_identity,
        display_name=display_name,
    )

    result = service.sign_in(identity)

    assert result.is_new_user is True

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
    assert account is not None
    assert login_identity is not None

    assert user.email == identity.email
    assert user.display_name == display_name

    assert account.user_id == user.id
    assert account.provider == "google"
    assert account.provider_subject == identity.subject
    assert account.email == identity.email

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 1
    assert count_records(session, LoginIdentity) == 1
    assert count_records(session, OAuthCredential) == 0


def test_service_recognizes_returning_google_user(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    first_result = service.sign_in(google_identity)
    second_result = service.sign_in(google_identity)

    assert first_result.is_new_user is True
    assert second_result.is_new_user is False

    assert second_result.user_id == first_result.user_id

    assert second_result.connected_account_id == first_result.connected_account_id

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 1
    assert count_records(session, LoginIdentity) == 1


@pytest.mark.parametrize(
    "email_belongs_to_another_user",
    [False, True],
)
def test_service_recognizes_existing_google_subject_after_email_change(
    service,
    login_identity_session,
    google_identity,
    email_belongs_to_another_user,
):
    session = login_identity_session

    first_result = service.sign_in(google_identity)

    changed_email = "updated-candidate@example.com"

    if email_belongs_to_another_user:
        session.add(User(email=changed_email))
        session.flush()

    updated_identity = replace(
        google_identity,
        email=changed_email,
        display_name="Updated Google Name",
    )

    second_result = service.sign_in(updated_identity)

    assert second_result.is_new_user is False
    assert second_result.user_id == first_result.user_id

    assert second_result.connected_account_id == first_result.connected_account_id

    user = session.get(User, first_result.user_id)

    account = session.get(
        ConnectedAccount,
        first_result.connected_account_id,
    )

    assert user.email == google_identity.email
    assert user.display_name == google_identity.display_name
    assert account.email == changed_email


def test_service_rejects_sign_in_with_existing_unlinked_email(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    session.add(
        User(
            email=google_identity.email,
            display_name="Existing User",
        )
    )

    session.flush()

    with pytest.raises(GoogleAccountError):
        service.sign_in(google_identity)

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 0
    assert count_records(session, LoginIdentity) == 0


def test_service_rejects_different_google_subject_with_existing_email(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    original_result = service.sign_in(google_identity)

    different_identity = replace(
        google_identity,
        subject="different-google-subject",
    )

    with pytest.raises(GoogleAccountError):
        service.sign_in(different_identity)

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 1
    assert count_records(session, LoginIdentity) == 1

    original_account = session.get(
        ConnectedAccount,
        original_result.connected_account_id,
    )

    assert original_account.provider_subject == google_identity.subject


def test_service_rejects_sign_in_using_integration_only_account(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    user = User(email="account-owner@example.com")

    session.add(user)
    session.flush()

    account = ConnectedAccount(
        user_id=user.id,
        provider="google",
        provider_subject=google_identity.subject,
        email=google_identity.email,
    )

    session.add(account)
    session.flush()

    with pytest.raises(GoogleAccountError):
        service.sign_in(google_identity)

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 1
    assert count_records(session, LoginIdentity) == 0


def test_service_does_not_commit_google_user_registration(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    result = service.sign_in(google_identity)

    assert session.get(User, result.user_id) is not None

    session.rollback()

    assert count_records(session, User) == 0
    assert count_records(session, ConnectedAccount) == 0
    assert count_records(session, LoginIdentity) == 0


def test_service_rolls_back_partial_google_user_registration(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    def fail_login_identity_creation(
        session,
        flush_context,
        instances,
    ):
        if any(isinstance(record, LoginIdentity) for record in session.new):
            raise RuntimeError("Simulated login identity creation failure")

    event.listen(
        session,
        "before_flush",
        fail_login_identity_creation,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Simulated login identity creation failure",
        ):
            service.sign_in(google_identity)
    finally:
        event.remove(
            session,
            "before_flush",
            fail_login_identity_creation,
        )

    assert count_records(session, User) == 0
    assert count_records(session, ConnectedAccount) == 0
    assert count_records(session, LoginIdentity) == 0


def test_service_rejects_account_removed_during_authentication(
    service,
    login_identity_session,
    google_identity,
    monkeypatch,
):
    session = login_identity_session

    result = service.sign_in(google_identity)

    account = session.get(
        ConnectedAccount,
        result.connected_account_id,
    )

    session.delete(account)
    session.flush()

    monkeypatch.setattr(
        service,
        "_find_google_account",
        lambda identity: account,
    )

    with pytest.raises(GoogleAccountError):
        service.sign_in(google_identity)


def test_service_rejects_failed_google_account_email_update(
    service,
    login_identity_session,
    google_identity,
    monkeypatch,
):
    result = service.sign_in(google_identity)

    updated_identity = replace(
        google_identity,
        email="changed-email@example.com",
    )

    monkeypatch.setattr(
        service._accounts,
        "update_email",
        lambda **kwargs: None,
    )

    with pytest.raises(GoogleAccountError):
        service.sign_in(updated_identity)

    account = login_identity_session.get(
        ConnectedAccount,
        result.connected_account_id,
    )

    assert account.email == google_identity.email


def test_service_propagates_unexpected_integrity_error(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    def invalidate_login_identity(
        session,
        flush_context,
        instances,
    ):
        for record in session.new:
            if isinstance(record, LoginIdentity):
                record.connected_account_id = uuid4()

    event.listen(
        session,
        "before_flush",
        invalidate_login_identity,
    )

    try:
        with pytest.raises(IntegrityError) as error:
            service.sign_in(google_identity)
    finally:
        event.remove(
            session,
            "before_flush",
            invalidate_login_identity,
        )

    assert error.value.orig.diag.constraint_name == (
        "fk_login_identities_connected_account_id_connected_accounts"
    )

    assert count_records(session, User) == 0
    assert count_records(session, ConnectedAccount) == 0
    assert count_records(session, LoginIdentity) == 0


def test_service_links_new_google_integration_account(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    sign_in_result = service.sign_in(google_identity)

    integration_identity = GoogleIdentity(
        subject="secondary-google-account",
        email="job-applications@example.com",
        display_name="Job Applications",
    )

    linked = service.link_account(
        user_id=sign_in_result.user_id,
        identity=integration_identity,
    )

    assert linked.is_new_account is True
    assert linked.user_id == sign_in_result.user_id

    assert linked.connected_account_id != sign_in_result.connected_account_id

    account = session.get(
        ConnectedAccount,
        linked.connected_account_id,
    )

    assert account is not None
    assert account.user_id == sign_in_result.user_id
    assert account.provider == "google"
    assert account.provider_subject == integration_identity.subject
    assert account.email == integration_identity.email

    assert (
        session.get(
            LoginIdentity,
            linked.connected_account_id,
        )
        is None
    )

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 2
    assert count_records(session, LoginIdentity) == 1
    assert count_records(session, OAuthCredential) == 0


@pytest.mark.parametrize(
    "account_kind",
    ["login", "integration"],
)
@pytest.mark.parametrize(
    "change_email",
    [False, True],
)
def test_service_reconnects_existing_owned_google_account(
    service,
    login_identity_session,
    google_identity,
    account_kind,
    change_email,
):
    session = login_identity_session

    sign_in_result = service.sign_in(google_identity)

    if account_kind == "login":
        identity = google_identity
        account_id = sign_in_result.connected_account_id
    else:
        identity = replace(
            google_identity,
            subject="secondary-google-subject",
            email="secondary@example.com",
        )

        first_link = service.link_account(
            user_id=sign_in_result.user_id,
            identity=identity,
        )

        account_id = first_link.connected_account_id

    reconnect_identity = (
        replace(
            identity,
            email="updated-integration@example.com",
        )
        if change_email
        else identity
    )

    linked = service.link_account(
        user_id=sign_in_result.user_id,
        identity=reconnect_identity,
    )

    assert linked.is_new_account is False
    assert linked.user_id == sign_in_result.user_id
    assert linked.connected_account_id == account_id

    account = session.get(ConnectedAccount, account_id)

    assert account.email == reconnect_identity.email

    user = session.get(User, sign_in_result.user_id)

    assert user.email == google_identity.email
    assert user.display_name == google_identity.display_name

    login_identity = session.get(
        LoginIdentity,
        account_id,
    )

    if account_kind == "login":
        assert login_identity is not None
    else:
        assert login_identity is None

    assert count_records(session, User) == 1
    assert count_records(session, LoginIdentity) == 1


def test_service_links_distinct_google_subject_with_shared_email(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    first_user = service.sign_in(google_identity)

    another_identity = GoogleIdentity(
        subject="another-user-primary-google-subject",
        email="another-user@example.com",
        display_name="Another User",
    )

    another_user = service.sign_in(another_identity)

    integration_identity = GoogleIdentity(
        subject="distinct-integration-google-subject",
        email=another_identity.email,
        display_name=None,
    )

    linked = service.link_account(
        user_id=first_user.user_id,
        identity=integration_identity,
    )

    assert linked.is_new_account is True
    assert linked.user_id == first_user.user_id
    assert linked.user_id != another_user.user_id

    account = session.get(
        ConnectedAccount,
        linked.connected_account_id,
    )

    assert account.provider_subject == integration_identity.subject
    assert account.email == another_identity.email

    assert (
        session.get(
            LoginIdentity,
            linked.connected_account_id,
        )
        is None
    )

    assert count_records(session, User) == 2
    assert count_records(session, ConnectedAccount) == 3
    assert count_records(session, LoginIdentity) == 2


@pytest.mark.parametrize(
    "account_kind",
    ["login", "integration"],
)
def test_service_rejects_google_account_owned_by_another_user(
    service,
    login_identity_session,
    google_identity,
    account_kind,
):
    session = login_identity_session

    first_user = service.sign_in(google_identity)

    another_identity = GoogleIdentity(
        subject="another-owner-google-subject",
        email="another-owner@example.com",
        display_name="Another Owner",
    )

    another_user = service.sign_in(another_identity)

    if account_kind == "login":
        target_identity = another_identity
        target_account_id = another_user.connected_account_id
    else:
        target_identity = GoogleIdentity(
            subject="another-owner-integration-subject",
            email="another-owner-integration@example.com",
            display_name=None,
        )

        linked = service.link_account(
            user_id=another_user.user_id,
            identity=target_identity,
        )

        target_account_id = linked.connected_account_id

    modified_identity = replace(
        target_identity,
        email="affiliation-changed@example.com",
    )

    with pytest.raises(GoogleAccountError):
        service.link_account(
            user_id=first_user.user_id,
            identity=modified_identity,
        )

    account = session.get(
        ConnectedAccount,
        target_account_id,
    )

    assert account.user_id == another_user.user_id
    assert account.email == target_identity.email

    assert count_records(session, User) == 2
    assert count_records(session, LoginIdentity) == 2


@pytest.mark.parametrize(
    "already_connected",
    [False, True],
)
def test_service_rejects_account_linking_for_nonexistent_user(
    service,
    login_identity_session,
    google_identity,
    already_connected,
):
    session = login_identity_session

    if already_connected:
        service.sign_in(google_identity)

    initial_user_count = count_records(session, User)

    initial_account_count = count_records(
        session,
        ConnectedAccount,
    )

    with pytest.raises(GoogleAccountError):
        service.link_account(
            user_id=uuid4(),
            identity=google_identity,
        )

    assert count_records(session, User) == initial_user_count

    assert count_records(session, ConnectedAccount) == initial_account_count


def test_linked_integration_account_cannot_authenticate_user(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    sign_in_result = service.sign_in(google_identity)

    integration_identity = GoogleIdentity(
        subject="integration-only-google-subject",
        email="integration-only@example.com",
        display_name=None,
    )

    linked = service.link_account(
        user_id=sign_in_result.user_id,
        identity=integration_identity,
    )

    with pytest.raises(GoogleAccountError):
        service.sign_in(integration_identity)

    assert (
        session.get(
            LoginIdentity,
            linked.connected_account_id,
        )
        is None
    )

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 2
    assert count_records(session, LoginIdentity) == 1


def test_service_does_not_commit_google_account_linking(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    sign_in_result = service.sign_in(google_identity)

    session.commit()

    integration_identity = GoogleIdentity(
        subject="rollback-integration-subject",
        email="rollback-integration@example.com",
        display_name=None,
    )

    linked = service.link_account(
        user_id=sign_in_result.user_id,
        identity=integration_identity,
    )

    assert (
        session.get(
            ConnectedAccount,
            linked.connected_account_id,
        )
        is not None
    )

    session.rollback()

    assert (
        session.get(
            ConnectedAccount,
            linked.connected_account_id,
        )
        is None
    )

    assert (
        session.get(
            User,
            sign_in_result.user_id,
        )
        is not None
    )

    assert (
        session.get(
            LoginIdentity,
            sign_in_result.connected_account_id,
        )
        is not None
    )


def test_service_rejects_account_removed_during_linking(
    service,
    login_identity_session,
    google_identity,
    monkeypatch,
):
    session = login_identity_session

    result = service.sign_in(google_identity)

    account = session.get(
        ConnectedAccount,
        result.connected_account_id,
    )

    session.delete(account)
    session.flush()

    monkeypatch.setattr(
        service,
        "_find_google_account",
        lambda identity: account,
    )

    with pytest.raises(GoogleAccountError):
        service.link_account(
            user_id=result.user_id,
            identity=google_identity,
        )


def test_service_rejects_failed_linked_account_email_update(
    service,
    login_identity_session,
    google_identity,
    monkeypatch,
):
    result = service.sign_in(google_identity)

    updated_identity = replace(
        google_identity,
        email="changed-linked-email@example.com",
    )

    monkeypatch.setattr(
        service._accounts,
        "update_email",
        lambda **kwargs: None,
    )

    with pytest.raises(GoogleAccountError):
        service.link_account(
            user_id=result.user_id,
            identity=updated_identity,
        )

    account = login_identity_session.get(
        ConnectedAccount,
        result.connected_account_id,
    )

    assert account.email == google_identity.email


def test_service_propagates_unexpected_linking_integrity_error(
    service,
    login_identity_session,
    google_identity,
):
    session = login_identity_session

    result = service.sign_in(google_identity)

    integration_identity = replace(
        google_identity,
        subject="invalid-integration-subject",
        email="invalid-integration@example.com",
    )

    def invalidate_account_owner(
        session,
        flush_context,
        instances,
    ):
        for record in session.new:
            if isinstance(record, ConnectedAccount):
                record.user_id = uuid4()

    event.listen(
        session,
        "before_flush",
        invalidate_account_owner,
    )

    try:
        with pytest.raises(IntegrityError) as error:
            service.link_account(
                user_id=result.user_id,
                identity=integration_identity,
            )
    finally:
        event.remove(
            session,
            "before_flush",
            invalidate_account_owner,
        )

    assert error.value.orig.diag.constraint_name == ("fk_connected_accounts_user_id_users")

    assert count_records(session, User) == 1
    assert count_records(session, ConnectedAccount) == 1
    assert count_records(session, LoginIdentity) == 1


def test_service_rejects_unresolvable_account_linking_conflict(
    service,
    login_identity_session,
    google_identity,
    monkeypatch,
):
    result = service.sign_in(google_identity)

    monkeypatch.setattr(
        service,
        "_find_google_account",
        lambda identity: None,
    )

    with pytest.raises(GoogleAccountError):
        service.link_account(
            user_id=result.user_id,
            identity=google_identity,
        )

    assert (
        count_records(
            login_identity_session,
            ConnectedAccount,
        )
        == 1
    )

    assert (
        count_records(
            login_identity_session,
            LoginIdentity,
        )
        == 1
    )


def test_service_recovers_owned_account_from_linking_conflict(
    service,
    login_identity_session,
    google_identity,
    monkeypatch,
):
    result = service.sign_in(google_identity)

    original_lookup = service._find_google_account

    lookup_count = 0

    def simulated_stale_lookup(identity):
        nonlocal lookup_count

        lookup_count += 1

        if lookup_count == 1:
            return None

        return original_lookup(identity)

    monkeypatch.setattr(
        service,
        "_find_google_account",
        simulated_stale_lookup,
    )

    linked = service.link_account(
        user_id=result.user_id,
        identity=google_identity,
    )

    assert linked.is_new_account is False
    assert linked.connected_account_id == result.connected_account_id
    assert linked.user_id == result.user_id
    assert lookup_count == 2

    assert (
        count_records(
            login_identity_session,
            ConnectedAccount,
        )
        == 1
    )
