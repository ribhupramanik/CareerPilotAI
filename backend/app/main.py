from fastapi import FastAPI

from app.core.config import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings if settings is not None else Settings()

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {
            "service": resolved_settings.service_name,
            "status": "healthy",
        }

    return application


app = create_app()
