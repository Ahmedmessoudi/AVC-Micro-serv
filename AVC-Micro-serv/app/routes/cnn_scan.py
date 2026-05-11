"""
AVC Microservice V3.1 — CNN Scan Route
========================================
POST /analyze-scan — CT scan CNN analysis only.
"""

import io
from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image
from loguru import logger
from app.models.model_loader import model_loader
from app.utils.medical_helpers import MEDICAL_DISCLAIMER_FR

router = APIRouter(tags=["CNN Scan"])


@router.post("/analyze-scan", summary="Analyze CT scan with CNN")
async def analyze_scan(
    file: UploadFile = File(..., description="CT scan image (PNG/JPEG)"),
):
    """
    Analyze a CT scan image using the fine-tuned EfficientNetB0 CNN.

    Returns: AVC type classification, probabilities, Grad-CAM visualization.
    """
    if not model_loader.cnn_service.is_loaded:
        raise HTTPException(status_code=503, detail="CNN model not loaded — train first")

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid image: {e}")

    result = model_loader.cnn_service.predict(image, include_grad_cam=True)
    result["disclaimer"] = MEDICAL_DISCLAIMER_FR

    logger.info(f"Scan analysis: {result.get('predicted_class')}")
    return result
