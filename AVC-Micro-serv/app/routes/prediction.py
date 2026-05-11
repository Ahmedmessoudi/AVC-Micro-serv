"""
AVC Microservice V3.1 — Prediction Route
==========================================
POST /predict — Full multi-modal AVC prediction pipeline.
"""

import time
import uuid
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional
from PIL import Image
import io
from loguru import logger

from app.core.config import settings
from app.models.model_loader import model_loader
from app.utils.medical_helpers import (
    get_risk_level, get_alert_level, get_treatment_guidance,
    AVC_TYPE_DESCRIPTIONS, MEDICAL_DISCLAIMER_FR, save_upload_file, cleanup_file,
)

router = APIRouter(tags=["Prediction"])


def _generate_explanation(avc_type: str, score: float, features: dict, fusion: dict) -> str:
    """Generate human-readable medical explanation."""
    parts = []

    if avc_type == "AVC_Ischemique":
        parts.append(f"⚠️ Risque d'AVC Ischémique détecté (score: {score:.0f}%).")
        parts.append("Zone hypodense potentielle sur le CT cérébral.")
        parts.append("Fenêtre thérapeutique pour thrombolyse: < 4.5 heures.")
    elif avc_type == "AVC_Hemorragique":
        parts.append(f"🔴 Risque d'AVC Hémorragique détecté (score: {score:.0f}%).")
        parts.append("⛔ Thrombolyse CONTRE-INDIQUÉE — hémorragie active suspectée.")
    elif avc_type == "AIT_Suspect":
        parts.append(f"⚠️ Risque d'AIT (Accident Ischémique Transitoire) — score: {score:.0f}%.")
        parts.append("CT normal mais facteurs de risque élevés. Bilan vasculaire urgent.")
    else:
        parts.append(f"Risque AVC faible (score: {score:.0f}%). Aucune anomalie majeure détectée.")

    factors = []
    if features.get("age", 0) and features["age"] >= 60:
        factors.append("âge avancé")
    if features.get("hypertension"):
        factors.append("hypertension")
    if features.get("heart_disease"):
        factors.append("maladie cardiaque")
    if features.get("smoking_status") == "smokes":
        factors.append("tabagisme actif")
    if features.get("atrial_fibrillation"):
        factors.append("fibrillation auriculaire")

    fast = fusion.get("fast_signs_count", 0)
    if fast > 0:
        factors.append(f"{fast} signe(s) FAST détecté(s)")

    if factors:
        parts.append(f"Facteurs de risque: {', '.join(factors)}.")

    return " ".join(parts)


@router.post("/predict", summary="Multi-modal AVC prediction")
async def predict(
    prompt: str = Form(..., description="Medical prompt describing patient symptoms"),
    scan_file: Optional[UploadFile] = File(None, description="CT scan image (PNG/JPEG)"),
    report_file: Optional[UploadFile] = File(None, description="Medical report (PDF/image)"),
):
    """
    Full multi-modal AVC prediction pipeline.

    1. NLP extracts risk factors from prompt
    2. CNN analyzes CT scan (if provided)
    3. VLM analyzes medical report (if provided)
    4. Fusion engine combines all sources
    5. Returns: AVC type, risk score, treatment guidance
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())

    logger.info(f"[{request_id}] Prediction request — prompt: {len(prompt)} chars")

    # --- 1. NLP Extraction ---
    nlp_features = model_loader.nlp_service.extract_features(prompt)

    # --- 2. CNN Analysis (if scan provided) ---
    cnn_result = None
    if scan_file:
        try:
            content = await scan_file.read()
            image = Image.open(io.BytesIO(content)).convert("RGB")
            cnn_result = model_loader.cnn_service.predict(image)
            logger.info(f"[{request_id}] CNN: {cnn_result.get('predicted_class')}")
        except Exception as e:
            logger.error(f"[{request_id}] CNN failed: {e}")

    # --- 3. VLM Analysis (if report provided) ---
    vlm_features = {}
    if report_file:
        try:
            file_path = await save_upload_file(report_file, subdir="medical_reports")
            vlm_result = model_loader.vlm_service.analyze_document(file_path)
            vlm_features = vlm_result.get("features", {})
            cleanup_file(file_path)
        except Exception as e:
            logger.error(f"[{request_id}] VLM failed: {e}")

    # --- 4. Feature Fusion ---
    merged = model_loader.fusion_service.merge_features(nlp_features, vlm_features)

    # --- 5. Risk Scoring ---
    risk_result = model_loader.risk_scorer.predict(merged)
    risk_score = risk_result.get("risk_score", 0.0)

    # --- 6. Final Fusion ---
    fusion_result = model_loader.fusion_service.compute_fusion_score(
        cnn_result=cnn_result, risk_score=risk_score, merged_features=merged,
    )

    avc_type = fusion_result["avc_type"]
    composite_score = fusion_result["composite_score"]
    confidence = fusion_result["confidence"]

    # --- Build Response ---
    risk_level = get_risk_level(composite_score)
    alert_level = get_alert_level(avc_type, composite_score)
    treatment = get_treatment_guidance(avc_type)
    desc = AVC_TYPE_DESCRIPTIONS.get(avc_type, AVC_TYPE_DESCRIPTIONS["Normal"])
    explanation = _generate_explanation(avc_type, composite_score, merged, fusion_result)

    processing_time = (time.time() - start_time) * 1000

    return {
        "request_id": request_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "avc_prediction": {
            "avc_type": avc_type,
            "avc_type_code": avc_type.lower().replace(" ", "_"),
            "risk_score": composite_score,
            "risk_level": risk_level,
            "confidence": round(confidence, 4),
            "alert_level": alert_level,
            "alert_message": f"⚠️ {desc['fr']}",
        },
        "cnn_results": cnn_result,
        "detected_risk_factors": {
            "from_prompt": {k: v for k, v in nlp_features.items() if v is not None and v != 0 and v is not False},
            "from_report": {k: v for k, v in vlm_features.items() if v is not None and v != 0 and v is not False},
        },
        "treatment_guidance": treatment,
        "medical_explanation": explanation,
        "disclaimer": MEDICAL_DISCLAIMER_FR,
        "processing_time_ms": round(processing_time, 1),
    }
