"""
AVC Microservice V3.1 — VLM Extraction Service
================================================
Post-processes Qwen2-VL output into AVC feature schema.
"""

from typing import Dict, Optional
from PIL import Image
from loguru import logger
from app.services.qwen_service import QwenService
from app.utils.pdf_utils import pdf_to_images, is_pdf


class VLMExtractionService:
    """Orchestrates VLM analysis of medical documents."""

    def __init__(self, qwen_service: QwenService):
        self.qwen = qwen_service

    def analyze_document(self, file_path: str) -> Dict:
        """
        Analyze a medical document (image or PDF) and extract features.

        For PDFs: converts each page to image, analyzes first page.
        """
        if not self.qwen.is_loaded:
            logger.warning("VLM not loaded — returning empty features")
            return {"features": {}, "raw_text": ""}

        if is_pdf(file_path):
            images = pdf_to_images(file_path)
            if not images:
                return {"features": {}, "raw_text": "PDF conversion failed"}
            image = images[0]  # Analyze first page
        else:
            image = Image.open(file_path).convert("RGB")

        raw_text = self.qwen.analyze_image(image)
        features = self.qwen.extract_features_from_text(raw_text)

        return {"features": features, "raw_text": raw_text}

    def analyze_image_direct(self, image: Image.Image) -> Dict:
        """Analyze a PIL Image directly."""
        if not self.qwen.is_loaded:
            return {"features": {}, "raw_text": ""}

        raw_text = self.qwen.analyze_image(image)
        features = self.qwen.extract_features_from_text(raw_text)
        return {"features": features, "raw_text": raw_text}
