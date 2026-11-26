"""FastAPI application entrypoint and lifespan management."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from drone_security.agent.analyst_agent import SecurityAnalystAgent
from drone_security.api.routes import router
from drone_security.config import AppSettings, load_settings
from drone_security.exceptions import DroneSecurityError
from drone_security.logging_utils import configure_logging
from drone_security.pipeline.runner import DroneSecurityPipeline
from drone_security.storage.repository import SecurityRepository


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level, resolved_settings.log_format)
        pipeline, db = DroneSecurityPipeline.from_settings(resolved_settings)
        repo = SecurityRepository(db)
        agent = SecurityAnalystAgent.from_settings(repo, resolved_settings)

        app_instance.state.settings = resolved_settings
        app_instance.state.db = db
        app_instance.state.repository = repo
        app_instance.state.pipeline = pipeline
        app_instance.state.agent = agent
        try:
            yield
        finally:
            db.close()

    app_instance = FastAPI(
        title="FlytBase Drone Security Analyst API",
        version="0.1.0",
        description="Multi-drone property security monitoring, FTS5 indexing, and LangChain analyst API.",
        lifespan=lifespan,
    )

    cors_regex = (resolved_settings.cors_origin_regex or "").strip() or None
    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.parsed_cors_origins,
        allow_origin_regex=cors_regex,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app_instance.exception_handler(DroneSecurityError)
    async def domain_error_handler(_: Request, exc: DroneSecurityError) -> JSONResponse:
        return JSONResponse(status_code=400, content=exc.to_dict())

    app_instance.include_router(router)
    return app_instance


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "drone_security.api.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
    )
