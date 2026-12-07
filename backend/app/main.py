"""FastAPI application skeleton for the Douyin video analysis service."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .admin import router as admin_router
from .frontend import router as frontend_router
from .review import router as review_router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application.

    Configuration always comes from environment variables; nothing is hardcoded.
    """
    settings = settings or get_settings()

    application = FastAPI(
        title="抖音短视频分析服务",
        description="抖音短视频剪辑分析与复刻配方生成 (API skeleton)",
        version="0.1.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allow_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(frontend_router)
    application.include_router(review_router)
    application.include_router(admin_router)

    @application.get("/health")
    def health() -> dict:
        """Liveness probe."""
        return {"status": "ok"}

    return application


app = create_app()
