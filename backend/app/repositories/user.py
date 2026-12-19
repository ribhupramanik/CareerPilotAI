from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import User


class UserRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def create(
        self,
        email: str,
        display_name: str | None = None,
    ) -> User:
        user = User(
            email=email,
            display_name=display_name,
        )

        self._session.add(user)
        self._session.flush()

        return user

    def get_by_id(self, user_id: UUID) -> User | None:
        return self._session.get(User, user_id)

    def get_by_email(self, email: str) -> User | None:
        statement = select(User).where(User.email == email)

        return self._session.execute(statement).scalar_one_or_none()

    def update_display_name(
        self,
        user_id: UUID,
        display_name: str | None,
    ) -> User | None:
        user = self.get_by_id(user_id)

        if user is None:
            return None

        user.display_name = display_name

        self._session.flush()

        return user
