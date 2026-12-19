from unittest.mock import MagicMock

import pytest
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from app.db.health import check_database_connection


@pytest.mark.parametrize(
    ("ping_result", "expected"),
    [
        (1, True),
        (0, False),
    ],
)
def test_check_database_connection_validates_ping_result(
    ping_result,
    expected,
):
    engine = MagicMock(spec=Engine)
    connection = engine.connect.return_value.__enter__.return_value
    connection.execute.return_value.scalar_one.return_value = ping_result

    result = check_database_connection(engine)

    assert result is expected

    engine.connect.assert_called_once()
    connection.execute.assert_called_once()

    query = connection.execute.call_args.args[0]

    assert str(query) == "SELECT 1"

    engine.connect.return_value.__exit__.assert_called_once()


def test_check_database_connection_returns_false_when_connection_fails():
    engine = MagicMock(spec=Engine)

    engine.connect.side_effect = OperationalError(
        None,
        None,
        RuntimeError("Synthetic connection failure"),
    )

    assert check_database_connection(engine) is False


def test_check_database_connection_returns_false_when_query_fails():
    engine = MagicMock(spec=Engine)
    connection = engine.connect.return_value.__enter__.return_value

    connection.execute.side_effect = OperationalError(
        "SELECT 1",
        None,
        RuntimeError("Synthetic query failure"),
    )

    assert check_database_connection(engine) is False

    engine.connect.return_value.__exit__.assert_called_once()
