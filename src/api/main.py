"""
FastAPI application entry point.

Mounts all route modules, configures CORS, and handles lifespan events
(database initialisation, model warm-up).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.routes import agent, assets, predict, mas
from src.api.schemas import HealthResponse
from src.data.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup and shutdown lifecycle handler."""
    logger.info("Starting Agentic-Mamba API …")
    init_db()
    logger.success("Database initialised.")
    yield
    logger.info("API shutting down.")


def create_app() -> FastAPI:
    """Factory function to build and configure the FastAPI application."""
    with open("config/config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    project_cfg = cfg.get("project", {})

    app = FastAPI(
        title="Agentic-Mamba API",
        description=(
            "Autonomous Risk & Intervention Engine — "
            "Mamba SSM predictive model + LangChain agent for industrial asset monitoring."
        ),
        version=project_cfg.get("version", "1.0.0"),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS (permissive for development; tighten in production)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(predict.router)
    app.include_router(agent.router)
    app.include_router(assets.router)
    app.include_router(mas.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health_check() -> HealthResponse:
        """System health check endpoint."""
        from pathlib import Path

        model_loaded = Path(os.getenv("CHECKPOINT_PATH", "checkpoints/mamba_rul.pt")).exists()
        db_ok = True
        try:
            from src.data.database import get_session
            with get_session() as session:
                session.execute(__import__("sqlalchemy").text("SELECT 1"))
        except Exception:
            db_ok = False

        return HealthResponse(
            status="ok",
            version=project_cfg.get("version", "1.0.0"),
            model_loaded=model_loaded,
            db_connected=db_ok,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    with open("config/config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    api_cfg = cfg.get("api", {})
    uvicorn.run(
        "src.api.main:app",
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        reload=True,
    )
