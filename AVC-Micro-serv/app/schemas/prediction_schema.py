"""
AVC Microservice V3.1 — Prediction Schemas
============================================
Full prediction response with AVC type, risk score, treatment guidance.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict
from datetime import datetime


class AVCPrediction(BaseModel):
    """AVC prediction sub-result."""
    avc_type: str = Field(description="Normal / AVC_Ischemique / AVC_Hemorragique / AIT_Suspect")
    avc_type_code: str = Field(description="Machine-readable code")
    risk_score: float = Field(description="Risk score 0-100%")
    risk_level: str = Field(description="Très faible / Faible / Modéré / Élevé / Très élevé")
    confidence: float = Field(description="Model confidence 0-1")
    alert_level: str = Field(description="ROUTINE / ALERTE / URGENCE")
    alert_message: str = Field(description="Clinical alert message")


class TreatmentGuidance(BaseModel):
    """Treatment guidance based on AVC type."""
    thrombolysis_eligible: bool = False
    contraindications: list = Field(default_factory=list)
    time_window_open: bool = False
    recommended_action: str = ""


class PredictionResponse(BaseModel):
    """Complete prediction response returned by POST /predict."""
    request_id: str = Field(description="UUID request identifier")
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    avc_prediction: AVCPrediction
    cnn_results: Optional[Dict] = Field(default=None, description="CNN analysis if scan provided")
    detected_risk_factors: Dict = Field(default_factory=dict)
    treatment_guidance: TreatmentGuidance
    medical_explanation: str = ""
    disclaimer: str = ""
    processing_time_ms: float = 0


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    model_loaded: bool = False
    vlm_loaded: bool = False
    risk_scorer_loaded: bool = False
    version: str = "3.1.0"
