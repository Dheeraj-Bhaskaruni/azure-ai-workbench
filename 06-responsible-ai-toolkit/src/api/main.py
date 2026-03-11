"""FastAPI application for the Responsible AI Toolkit."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import bias, compliance, explainability, red_team, toxicity
from src.api.schemas import HealthResponse
from src.config.logging_config import get_logger, setup_logging
from src.config.settings import get_settings

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for startup/shutdown."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger.info(
        "application_starting",
        app=settings.app_name,
        environment=settings.environment.value,
    )
    yield
    logger.info("application_shutting_down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description=(
            "A comprehensive toolkit for evaluating and improving the responsibility, "
            "safety, fairness, and transparency of AI systems. Provides toxicity detection, "
            "bias analysis, explainability, red-teaming, privacy, and compliance tools."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(toxicity.router, prefix="/api/v1")
    app.include_router(bias.router, prefix="/api/v1")
    app.include_router(explainability.router, prefix="/api/v1")
    app.include_router(red_team.router, prefix="/api/v1")
    app.include_router(compliance.router, prefix="/api/v1")

    @app.get("/health", response_model=HealthResponse, tags=["health"])
    async def health_check() -> HealthResponse:
        """Check application health."""
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            components={
                "api": "healthy",
                "toxicity": "available",
                "bias": "available",
                "explainability": "available",
                "red_team": "available",
                "compliance": "available",
            },
        )

    @app.get("/", tags=["root"])
    async def root() -> dict:
        """Root endpoint with API information."""
        return {
            "name": settings.app_name,
            "version": "1.0.0",
            "docs": "/docs",
            "health": "/health",
            "api_prefix": "/api/v1",
            "modules": [
                "toxicity",
                "bias",
                "explainability",
                "red-team",
                "compliance",
            ],
        }

    return app


app = create_app()
