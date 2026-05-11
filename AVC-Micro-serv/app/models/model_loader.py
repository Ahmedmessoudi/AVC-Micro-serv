"""
AVC Microservice V3.1 — Model Loader (Singleton)
==================================================
Central loader for all models: CNN, Risk Scorer, Qwen2-VL.
"""

from loguru import logger
from app.services.cnn_service import CNNService
from app.services.qwen_service import QwenService
from app.services.vlm_extraction_service import VLMExtractionService
from app.services.nlp_service import NLPService
from app.services.risk_scorer import RiskScorer
from app.services.fusion_service import FusionService


class ModelLoader:
    """Singleton model loader — loads all models at startup."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.cnn_service = CNNService()
        self.qwen_service = QwenService()
        self.vlm_service = VLMExtractionService(self.qwen_service)
        self.nlp_service = NLPService()
        self.risk_scorer = RiskScorer()
        self.fusion_service = FusionService()
        self._initialized = True

    def load_all(self):
        """Load all models at application startup."""
        logger.info("Loading all models...")
        self.cnn_service.load_models()
        self.risk_scorer.load()
        # VLM loaded lazily on first request (heavy model)
        logger.info("Model loading complete")

    def load_vlm(self):
        """Explicitly load VLM (Qwen2-VL) — called on demand."""
        self.qwen_service.load_model()

    @property
    def is_ready(self) -> bool:
        """Check if minimum required models are loaded."""
        return self.risk_scorer.is_loaded or self.cnn_service.is_loaded


# Singleton instance
model_loader = ModelLoader()
