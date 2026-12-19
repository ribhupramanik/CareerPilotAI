from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError


def check_database_connection(engine: Engine) -> bool:
    try:
        with engine.connect() as connection:
            result = connection.execute(text("SELECT 1")).scalar_one()

            return result == 1
    except SQLAlchemyError:
        return False
