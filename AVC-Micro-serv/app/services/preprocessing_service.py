"""
AVC Microservice V3.1 — Preprocessing Service
===============================================
Tabular data preprocessing for risk scoring.
"""

import numpy as np
import joblib
from typing import Dict, Optional
from loguru import logger
from app.core.config import settings


class PreprocessingService:
    """Preprocess patient features for risk model inference."""

    def __init__(self):
        self.scaler = None
        self.encoders = None

    def load_artifacts(self):
        """Load saved scaler and encoders."""
        try:
            import os
            if os.path.exists(settings.scaler_path):
                self.scaler = joblib.load(settings.scaler_path)
            if os.path.exists(settings.encoder_path):
                self.encoders = joblib.load(settings.encoder_path)
            logger.info("Preprocessing artifacts loaded")
        except Exception as e:
            logger.error(f"Failed to load preprocessing artifacts: {e}")

    def preprocess_features(self, features: Dict) -> np.ndarray:
        """Convert raw features dict to model-ready array."""
        values = []
        for col in settings.risk_feature_columns:
            val = features.get(col, 0)

            # Encode categorical
            if col in settings.categorical_features and self.encoders:
                encoder = self.encoders.get(col)
                if encoder:
                    try:
                        val = encoder.transform([str(val)])[0]
                    except (ValueError, KeyError):
                        val = 0

            values.append(float(val) if val is not None else 0.0)

        array = np.array([values])

        # Scale numeric
        if self.scaler:
            numeric_idx = [
                settings.risk_feature_columns.index(c)
                for c in settings.numeric_features
            ]
            array[:, numeric_idx] = self.scaler.transform(array[:, numeric_idx])

        return array
