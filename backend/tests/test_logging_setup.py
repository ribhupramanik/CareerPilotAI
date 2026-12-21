import json
import logging

import pytest

from app.core.logging import JsonLogFormatter, configure_logging


@pytest.fixture(autouse=True)
def isolate_application_logger():
    logger = logging.getLogger("careerpilot")

    original_handlers = logger.handlers[:]
    original_level = logger.level
    original_propagate = logger.propagate
    original_disabled = logger.disabled

    logger.handlers.clear()
    logger.propagate = True
    logger.disabled = False

    try:
        yield
    finally:
        for handler in logger.handlers:
            if handler.name == "careerpilot-json":
                handler.close()

        logger.handlers[:] = original_handlers
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        logger.disabled = original_disabled


def test_configure_logging_sets_up_application_logger():
    logger = configure_logging("INFO")

    assert logger.name == "careerpilot"
    assert logger.level == logging.INFO
    assert logger.propagate is False
    assert len(logger.handlers) == 1

    handler = logger.handlers[0]

    assert isinstance(handler, logging.StreamHandler)
    assert isinstance(handler.formatter, JsonLogFormatter)


def test_configure_logging_is_idempotent():
    first_logger = configure_logging("INFO")
    second_logger = configure_logging("DEBUG")

    assert first_logger is second_logger
    assert second_logger.level == logging.DEBUG
    assert len(second_logger.handlers) == 1


def test_configure_logging_outputs_json_and_respects_log_level(capsys):
    logger = configure_logging("INFO")

    logger.debug("Debug message")
    logger.info("Application initialized")

    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()

    assert len(lines) == 1

    payload = json.loads(lines[0])

    assert payload["level"] == "INFO"
    assert payload["message"] == "Application initialized"


def test_configure_logging_does_not_modify_root_logger():
    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level

    configure_logging("DEBUG")

    assert root_logger.handlers == original_handlers
    assert root_logger.level == original_level


def test_configure_logging_preserves_existing_handlers():
    logger = logging.getLogger("careerpilot")
    existing_handler = logging.NullHandler()

    logger.addHandler(existing_handler)

    configured_logger = configure_logging("INFO")

    assert existing_handler in configured_logger.handlers
    assert len(configured_logger.handlers) == 2

    configure_logging("DEBUG")

    assert len(configured_logger.handlers) == 2
