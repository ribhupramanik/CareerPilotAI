import json
import logging
import sys
from datetime import UTC, datetime


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        request_id = getattr(record, "request_id", None)

        if request_id is not None:
            payload["request_id"] = str(request_id)

        for field in ("method", "status_code", "duration_ms"):
            if field in record.__dict__:
                payload[field] = record.__dict__[field]

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("careerpilot")
    logger.setLevel(level)
    logger.propagate = False
    logger.disabled = False

    for handler in logger.handlers:
        if handler.name == "careerpilot-json":
            handler.setLevel(level)
            return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.set_name("careerpilot-json")
    handler.setLevel(level)
    handler.setFormatter(JsonLogFormatter())

    logger.addHandler(handler)

    return logger
