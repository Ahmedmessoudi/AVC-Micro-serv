"""
AVC Microservice V3.1 — Health Routes
=======================================
GET /, GET /health, GET /ready
"""

from fastapi import APIRouter
from app.core.config import settings
from app.models.model_loader import model_loader
from app.utils.medical_helpers import MEDICAL_DISCLAIMER_FR

router = APIRouter(tags=["Health"])


@router.get("/", summary="Service info")
async def root():
    """Return service information and available endpoints."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "endpoints": {
            "GET /": "Service information",
            "GET /health": "Health check",
            "GET /ready": "Readiness check",
            "POST /predict": "Multi-modal AVC prediction",
            "POST /analyze-scan": "CT scan CNN analysis",
            "POST /analyze-report": "Medical report VLM analysis",
        },
        "avc_classes": settings.avc_classes_multiclass,
        "disclaimer": MEDICAL_DISCLAIMER_FR,
    }


@router.get("/health", summary="Health check")
async def health():
    """Liveness probe — is the service running?"""
    return {
        "status": "healthy",
        "model_loaded": model_loader.cnn_service.is_loaded,
        "vlm_loaded": model_loader.qwen_service.is_loaded,
        "risk_scorer_loaded": model_loader.risk_scorer.is_loaded,
        "version": settings.app_version,
    }


@router.get("/ready", summary="Readiness check")
async def ready():
    """Readiness probe — is the service ready to serve predictions?"""
    is_ready = model_loader.is_ready
    return {
        "ready": is_ready,
        "cnn_loaded": model_loader.cnn_service.is_loaded,
        "risk_scorer_loaded": model_loader.risk_scorer.is_loaded,
    }
