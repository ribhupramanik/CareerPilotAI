from alembic.config import Config

from app.core.config import BACKEND_DIR


def create_alembic_config() -> Config:
    return Config(str(BACKEND_DIR / "alembic.ini"))
