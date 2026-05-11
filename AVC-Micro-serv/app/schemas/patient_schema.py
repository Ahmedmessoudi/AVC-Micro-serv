"""
AVC Microservice V3.1 — Patient Schemas
=========================================
Pydantic models for patient features and risk factors.
"""

from pydantic import BaseModel, Field
from typing import Optional


class PatientFeatures(BaseModel):
    """Extracted patient features from NLP/VLM."""
    gender: Optional[str] = None
    age: Optional[float] = None
    hypertension: int = 0
    heart_disease: int = 0
    ever_married: Optional[str] = None
    work_type: Optional[str] = None
    Residence_type: Optional[str] = None
    avg_glucose_level: Optional[float] = None
    bmi: Optional[float] = None
    smoking_status: Optional[str] = None
    # AVC-specific FAST signs
    facial_asymmetry: bool = False
    arm_weakness: bool = False
    speech_disorder: bool = False
    sudden_onset: bool = False
    atrial_fibrillation: bool = False


class RiskFactorSummary(BaseModel):
    """Summary of detected risk factors."""
    from_prompt: dict = Field(default_factory=dict)
    from_report: dict = Field(default_factory=dict)
    fast_signs_detected: int = Field(default=0, description="Number of FAST signs")
