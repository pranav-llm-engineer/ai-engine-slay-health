from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.api.v1.pathology import router as pathology_router
from app.api.v1.health import router as health_router
from app.api.v1.ingestion import router as ingestion_router
from app.agents.pathology.graph import get_pathology_graph

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: warm up the LangGraph graph instance.
    The graph compile step is expensive (builds the Pregel executor).
    Doing it here means zero cold-start penalty on the first request.
    """
    configure_logging()
    settings = get_settings()
    logger.info("SlayHealth Pathology Agent starting", env=settings.APP_ENV)

    # Warm up graph
    _ = get_pathology_graph()
    logger.info("LangGraph pathology graph compiled and ready")

    yield  # App is running

    logger.info("SlayHealth Pathology Agent shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="SlayHealth Pathology Agent API",
        description="AI-powered pathology domain analysis for premarital health intelligence",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.APP_ENV == "development" else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.APP_ENV == "development" else ["https://slay.health"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(pathology_router, prefix="/api/v1/pathology", tags=["Pathology"])
    app.include_router(health_router, prefix="/api/v1", tags=["Health"])
    app.include_router(ingestion_router, prefix="/api/v1/ingestion", tags=["Ingestion"])

    return app


app = create_app()
