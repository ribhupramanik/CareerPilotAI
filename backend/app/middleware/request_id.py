import logging
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("careerpilot.http")


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id

        started_at = perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]

                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id

            await send(message)

        def log_request(level: int, message: str) -> None:
            duration_ms = round((perf_counter() - started_at) * 1000, 2)

            logger.log(
                level,
                message,
                extra={
                    "request_id": request_id,
                    "method": scope["method"],
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            log_request(logging.ERROR, "Request failed")
            raise
        else:
            log_request(logging.INFO, "Request completed")
