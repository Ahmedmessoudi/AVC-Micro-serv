"""
AVC Microservice V3.1 — Risk Scorer
=====================================
Tabular risk scoring using XGBoost (Dataset 3).
Predicts AVC/AIT risk from clinical features extracted by NLP/VLM.
"""

import os
import numpy as np
import joblib
from typing import Dict, Optional
from loguru import logger
from app.core.config import settings


class RiskScorer:
    """XGBoost-based AVC/AIT risk scorer from tabular features."""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.encoders = None
        self.is_loaded = False

    def load(self):
        """Load trained risk model, scaler, and encoders."""
        try:
            if os.path.exists(settings.risk_model_path):
                self.model = joblib.load(settings.risk_model_path)
                self.scaler = joblib.load(settings.scaler_path)
                self.encoders = joblib.load(settings.encoder_path)
                self.is_loaded = True
                logger.info("Risk scorer loaded")
            else:
                logger.warning(f"Risk model not found: {settings.risk_model_path}")
        except Exception as e:
            logger.error(f"Failed to load risk scorer: {e}")

    def predict(self, features: Dict) -> Dict:
        """
        Predict AVC/AIT risk from patient features.

        Returns:
            risk_score (0-100), risk_probability, prediction (0/1)
        """
        if not self.is_loaded:
            return {"risk_score": 0.0, "risk_probability": 0.0, "prediction": 0}

        try:
            # Prepare features in correct order
            feature_values = self._prepare_features(features)
            feature_array = np.array([feature_values])

            # Scale numeric features
            numeric_idx = [
                settings.risk_feature_columns.index(c)
                for c in settings.numeric_features
            ]
            feature_array[:, numeric_idx] = self.scaler.transform(
                feature_array[:, numeric_idx].astype(float)
            )

            # Predict
            prediction = int(self.model.predict(feature_array)[0])

            # Probability
            if hasattr(self.model, "predict_proba"):
                proba = float(self.model.predict_proba(feature_array)[0][1])
            else:
                proba = float(prediction)

            risk_score = proba * 100

            return {
                "risk_score": round(risk_score, 1),
                "risk_probability": round(proba, 4),
                "prediction": prediction,
            }

        except Exception as e:
            logger.error(f"Risk prediction failed: {e}")
            return {"risk_score": 0.0, "risk_probability": 0.0, "prediction": 0}

    def _prepare_features(self, features: Dict) -> list:
        """Convert feature dict to ordered array matching training format."""
        values = []
        for col in settings.risk_feature_columns:
            val = features.get(col)

            # Apply default values
            if val is None:
                defaults = {
                    "gender": "Male", "age": 43.0, "hypertension": 0,
                    "heart_disease": 0, "ever_married": "Yes",
                    "work_type": "Private", "Residence_type": "Urban",
                    "avg_glucose_level": 106.0, "bmi": 28.9,
                    "smoking_status": "never smoked",
                }
                val = defaults.get(col, 0)

            # Encode categorical features
            if col in settings.categorical_features and self.encoders:
                encoder = self.encoders.get(col)
                if encoder:
                    try:
                        val = encoder.transform([str(val)])[0]
                    except ValueError:
                        # Unknown category — use most frequent
                        val = 0

            values.append(float(val))
        return values
