"""
AVC Microservice V3.1 — Scan Schemas
======================================
Pydantic models for CT scan input/output.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict


class ScanResult(BaseModel):
    """CNN scan analysis result."""
    binary_result: str = Field(description="Binary: Normal or Stroke")
    binary_confidence: float = Field(description="Confidence 0-1")
    multiclass_probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Per-class probabilities: Normal, AVC_Ischemique, AVC_Hemorragique",
    )
    predicted_class: str = Field(description="Top predicted class")
    grad_cam_image: Optional[str] = Field(default=None, description="Base64 Grad-CAM overlay")
    ct_findings: Optional[str] = Field(default=None, description="Textual CT findings")


class ScanRequest(BaseModel):
    """Input metadata for scan analysis."""
    apply_clahe: bool = Field(default=True, description="Apply CLAHE contrast enhancement")
    include_grad_cam: bool = Field(default=True, description="Generate Grad-CAM visualization")
