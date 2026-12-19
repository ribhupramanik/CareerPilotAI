from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import Settings
from app.core.logging import configure_logging
from app.middleware.request_id import RequestIdMiddleware


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger = configure_logging(resolved_settings.log_level)
        logger.info("Application started")

        try:
            yield
        finally:
            logger.info("Application stopped")

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )

    application.add_middleware(RequestIdMiddleware)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {
            "service": resolved_settings.service_name,
            "status": "healthy",
        }

    return application


app = create_app()
