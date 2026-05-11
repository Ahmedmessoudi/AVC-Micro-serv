"""
AVC Microservice V3.1 — Medical Helpers
========================================
AVC-specific constants, clinical mappings, treatment guidance.
3 classes: Normal / AVC_Ischemique / AVC_Hemorragique + AIT proxy.
"""

import os
import uuid
from fastapi import UploadFile
from loguru import logger
from app.core.config import settings

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
ALLOWED_PDF_EXTENSIONS = {".pdf"}
ALL_ALLOWED = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_PDF_EXTENSIONS

AVC_TYPE_DESCRIPTIONS = {
    "Normal": {
        "fr": "Aucune anomalie détectée sur l'imagerie cérébrale.",
        "en": "No abnormality detected on brain imaging.",
    },
    "AVC_Ischemique": {
        "fr": "AVC Ischémique suspecté — occlusion artérielle cérébrale. Fenêtre thérapeutique < 4.5h pour thrombolyse.",
        "en": "Ischemic Stroke suspected — cerebral arterial occlusion. Therapeutic window < 4.5h for thrombolysis.",
    },
    "AVC_Hemorragique": {
        "fr": "AVC Hémorragique suspecté — saignement intracrânien. Thrombolyse CONTRE-INDIQUÉE.",
        "en": "Hemorrhagic Stroke suspected — intracranial bleeding. Thrombolysis CONTRAINDICATED.",
    },
    "AIT_Suspect": {
        "fr": "Risque d'AIT (Accident Ischémique Transitoire) — CT normal mais facteurs de risque élevés. Urgence médicale.",
        "en": "TIA risk (Transient Ischemic Attack) — normal CT but high risk factors. Medical emergency.",
    },
}

RISK_LEVELS = {
    "Très faible": (0, 20),
    "Faible": (20, 40),
    "Modéré": (40, 60),
    "Élevé": (60, 80),
    "Très élevé": (80, 100),
}

MEDICAL_DISCLAIMER_FR = (
    "⚠️ AVERTISSEMENT MÉDICAL : Ce résultat est fourni à titre indicatif uniquement. "
    "Il ne constitue PAS un diagnostic médical. Toute décision clinique reste sous "
    "la responsabilité du médecin. Consultez un professionnel de santé."
)

MEDICAL_DISCLAIMER_EN = (
    "⚠️ MEDICAL WARNING: This result is provided for informational purposes only. "
    "It does NOT constitute a medical diagnosis."
)


def get_risk_level(score: float) -> str:
    """Classify risk score (0-100) into a human-readable level."""
    for level, (low, high) in RISK_LEVELS.items():
        if low <= score < high:
            return level
    return "Très élevé"


def get_alert_level(avc_type: str, risk_score: float) -> str:
    """Determine clinical alert level."""
    if avc_type != "Normal" and risk_score >= settings.urgent_risk_threshold:
        return "URGENCE"
    elif avc_type != "Normal":
        return "ALERTE"
    return "ROUTINE"


def get_treatment_guidance(avc_type: str) -> dict:
    """Generate treatment guidance based on AVC type."""
    if avc_type == "Normal":
        return {
            "thrombolysis_eligible": False,
            "contraindications": [],
            "time_window_open": False,
            "recommended_action": "Surveillance clinique standard.",
        }
    elif avc_type == "AVC_Ischemique":
        return {
            "thrombolysis_eligible": True,
            "contraindications": ["Hémorragie active", "Chirurgie récente", "TA > 185/110"],
            "time_window_open": True,
            "recommended_action": "Évaluation neurologique urgente + IRM DWI. Fenêtre thrombolyse < 4.5h.",
        }
    elif avc_type == "AVC_Hemorragique":
        return {
            "thrombolysis_eligible": False,
            "contraindications": ["Thrombolyse CONTRE-INDIQUÉE — hémorragie active"],
            "time_window_open": False,
            "recommended_action": "Neurochirurgie en urgence. Contrôle tensionnel strict.",
        }
    else:  # AIT_Suspect
        return {
            "thrombolysis_eligible": False,
            "contraindications": [],
            "time_window_open": False,
            "recommended_action": "Score ABCD2, bilan vasculaire urgent dans les 24h.",
        }


def get_file_type(filename: str) -> str:
    """Determine file type from extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    elif ext in ALLOWED_PDF_EXTENSIONS:
        return "pdf"
    return "unknown"


async def save_upload_file(upload_file: UploadFile, subdir: str = "ct_scans") -> str:
    """Save uploaded file to disk with unique name."""
    upload_path = os.path.join(settings.upload_dir, subdir)
    os.makedirs(upload_path, exist_ok=True)

    ext = os.path.splitext(upload_file.filename or "")[1].lower()
    if ext not in ALL_ALLOWED:
        raise ValueError(f"Unsupported format: {ext}")

    content = await upload_file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise ValueError(f"File too large: {size_mb:.1f} MB (max: {settings.max_upload_size_mb} MB)")

    unique_name = f"{uuid.uuid4().hex}{ext}"
    file_path = os.path.join(upload_path, unique_name)
    with open(file_path, "wb") as f:
        f.write(content)
    logger.info(f"File saved: {file_path} ({size_mb:.2f} MB)")
    return file_path


def cleanup_file(file_path: str):
    """Remove temporary file."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e:
        logger.warning(f"Cleanup failed {file_path}: {e}")
