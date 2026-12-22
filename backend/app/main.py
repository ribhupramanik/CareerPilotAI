from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager

from fastapi import FastAPI, Response, status

from app.api.auth import router as auth_router
from app.api.gmail import router as gmail_router
from app.core.config import Settings
from app.core.logging import configure_logging
from app.db.health import check_database_connection
from app.db.session import create_database_engine, create_session_factory
from app.middleware.request_id import RequestIdMiddleware


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger = configure_logging(resolved_settings.log_level)

        try:
            with ExitStack() as resources:
                if resolved_settings.database_url is not None:
                    engine = create_database_engine(resolved_settings)
                    resources.callback(engine.dispose)

                    application.state.database_engine = engine
                    application.state.session_factory = create_session_factory(engine)

                logger.info("Application started")

                yield
        finally:
            application.state.database_engine = None
            application.state.session_factory = None

            logger.info("Application stopped")

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )

    application.state.settings = resolved_settings
    application.state.database_engine = None
    application.state.session_factory = None

    application.add_middleware(RequestIdMiddleware)

    application.include_router(auth_router)
    application.include_router(gmail_router)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {
            "service": resolved_settings.service_name,
            "status": "healthy",
        }

    @application.get("/ready")
    def readiness(response: Response) -> dict[str, str]:
        engine = application.state.database_engine

        if engine is not None and check_database_connection(engine):
            return {
                "service": resolved_settings.service_name,
                "status": "ready",
                "database": "healthy",
            }

        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return {
            "service": resolved_settings.service_name,
            "status": "not_ready",
            "database": "unavailable",
        }

    return application


app = create_app()
