"""FastAPI application factory.

A factory function rather than a module-level `app = FastAPI()` so tests
can construct a fresh app with overridden settings/dependencies instead of
importing a singleton that's already wired to production config.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from tgpp_rag.logging import configure_logging, get_logger
from tgpp_rag.retrieval.pipeline import BM25NotFittedError
from tgpp_rag.service.routes import chat, health, specs
from tgpp_rag.settings import Settings, get_settings

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "starting tgpp-rag service (llm=%s/%s, qdrant=%s)",
            settings.llm.provider,
            settings.llm.model,
            settings.qdrant.url,
        )
        yield

    app = FastAPI(
        title="3GPP Standards RAG",
        description=(
            "Grounded question answering over 3GPP telecom standards. "
            "Every answer is verified against its cited source before being returned; "
            "if the evidence doesn't support a claim, that claim is stripped or the "
            "system abstains outright rather than guessing."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(BM25NotFittedError)
    async def _not_ingested(_: Request, exc: BM25NotFittedError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    app.include_router(health.router, prefix="/api")
    app.include_router(specs.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")

    return app


app = create_app()
