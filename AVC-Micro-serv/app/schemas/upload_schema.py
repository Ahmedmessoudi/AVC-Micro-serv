"""
AVC Microservice V3.1 — Upload Schemas
========================================
"""

from pydantic import BaseModel, Field
from typing import Optional


class UploadResponse(BaseModel):
    """Response after file upload and VLM analysis."""
    filename: str
    file_type: str
    extracted_features: dict = Field(default_factory=dict)
    raw_vlm_text: Optional[str] = None
    disclaimer: str = ""
