"""
AVC Microservice V3.1 — Upload / Report Analysis Route
========================================================
POST /analyze-report — VLM analysis of medical reports (PDF/image).
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from loguru import logger
from app.models.model_loader import model_loader
from app.utils.medical_helpers import (
    MEDICAL_DISCLAIMER_FR, save_upload_file, cleanup_file, get_file_type,
)

router = APIRouter(tags=["Upload"])


@router.post("/analyze-report", summary="Analyze medical report with VLM")
async def analyze_report(
    file: UploadFile = File(..., description="Medical report (PDF or image)"),
):
    """
    Analyze a medical report using Qwen2-VL.
    Extracts clinical features (glucose, blood pressure, etc.) from the document.
    """
    if not model_loader.qwen_service.is_loaded:
        # Try lazy loading
        model_loader.load_vlm()
        if not model_loader.qwen_service.is_loaded:
            raise HTTPException(status_code=503, detail="VLM (Qwen2-VL) not available")

    file_type = get_file_type(file.filename or "")
    if file_type not in ("image", "pdf"):
        raise HTTPException(status_code=422, detail="Unsupported file type. Use PDF or image.")

    try:
        file_path = await save_upload_file(file, subdir="medical_reports")
        result = model_loader.vlm_service.analyze_document(file_path)
        cleanup_file(file_path)

        return {
            "filename": file.filename,
            "file_type": file_type,
            "extracted_features": result.get("features", {}),
            "raw_vlm_text": result.get("raw_text", ""),
            "disclaimer": MEDICAL_DISCLAIMER_FR,
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Report analysis failed: {e}")
        raise HTTPException(status_code=500, detail="Report analysis failed")
