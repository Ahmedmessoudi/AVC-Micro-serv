"""
AVC Microservice V3.1 — FastAPI Main
======================================
Entry point with lifespan management, CORS, route registration.
"""

import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.core.config import settings
from app.models.model_loader import model_loader
from app.routes import health, prediction, cnn_scan, upload


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, cleanup at shutdown."""
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    start = time.time()
    model_loader.load_all()
    logger.info(f"Startup complete in {time.time() - start:.2f}s")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Microservice multimodal de détection des AVC par IA. "
        "Combine CNN (CT scans), NLP (prompts médicaux), et VLM (bilans médicaux). "
        "⚠️ Outil d'aide — ne constitue PAS un diagnostic médical."
    ),
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(health.router)
app.include_router(prediction.router)
app.include_router(cnn_scan.router)
app.include_router(upload.router)
