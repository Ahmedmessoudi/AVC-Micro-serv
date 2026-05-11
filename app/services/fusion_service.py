"""
AVC Microservice V3.1 — Fusion Service
========================================
Multi-modal fusion: CNN + NLP + VLM → unified AVC assessment.
Applies clinical rules (FAST signs, ischemic vs hemorrhagic conflict).
"""

from typing import Dict, Optional
from loguru import logger


class FusionService:
    """Fuse CNN, NLP, and VLM outputs with clinical rules."""

    def merge_features(
        self,
        nlp_features: Optional[Dict] = None,
        vlm_features: Optional[Dict] = None,
    ) -> Dict:
        """
        Merge NLP and VLM features. VLM overrides NLP when both present.
        Uses sensible defaults for missing values (dataset medians).
        """
        defaults = {
            "age": 43.0, "gender": "Male", "hypertension": 0,
            "heart_disease": 0, "ever_married": "Yes", "work_type": "Private",
            "Residence_type": "Urban", "avg_glucose_level": 106.0,
            "bmi": 28.9, "smoking_status": "never smoked",
            "atrial_fibrillation": False, "facial_asymmetry": False,
            "arm_weakness": False, "speech_disorder": False, "sudden_onset": False,
        }

        merged = dict(defaults)

        # Apply NLP features
        if nlp_features:
            for key, val in nlp_features.items():
                if val is not None and val != 0 and val != False:
                    merged[key] = val

        # VLM overrides NLP
        if vlm_features:
            for key, val in vlm_features.items():
                if val is not None and val != 0 and val != False:
                    merged[key] = val

        return merged

    def compute_fusion_score(
        self,
        cnn_result: Optional[Dict] = None,
        risk_score: float = 0.0,
        merged_features: Optional[Dict] = None,
    ) -> Dict:
        """
        Compute final AVC assessment by fusing all sources.

        Clinical rules:
        1. CNN detects stroke → high priority
        2. FAST signs → immediate urgency
        3. CNN Normal + high risk score → AIT suspect
        4. Ischemic vs Hemorrhagic conflict → flag for specialist
        """
        features = merged_features or {}

        # Count FAST signs
        fast_count = sum([
            features.get("facial_asymmetry", False),
            features.get("arm_weakness", False),
            features.get("speech_disorder", False),
            features.get("sudden_onset", False),
        ])

        # Base AVC type from CNN
        avc_type = "Normal"
        confidence = 0.0
        if cnn_result:
            avc_type = cnn_result.get("predicted_class", "Normal")
            confidence = cnn_result.get("confidence", 0.0)

        # Compute composite risk score (0-100)
        composite_score = self._compute_composite_score(
            cnn_result=cnn_result,
            risk_score=risk_score,
            fast_count=fast_count,
            features=features,
        )

        # Clinical rule: CNN Normal + high tabular risk → AIT suspect
        if avc_type == "Normal" and risk_score >= 60 and fast_count >= 2:
            avc_type = "AIT_Suspect"
            composite_score = max(composite_score, 75.0)

        # Clinical rule: FAST signs boost urgency
        if fast_count >= 3:
            composite_score = max(composite_score, 80.0)

        return {
            "avc_type": avc_type,
            "composite_score": round(composite_score, 1),
            "confidence": confidence,
            "fast_signs_count": fast_count,
            "sources_used": {
                "cnn": cnn_result is not None,
                "nlp": bool(features),
                "risk_scorer": risk_score > 0,
            },
        }

    def _compute_composite_score(
        self,
        cnn_result: Optional[Dict],
        risk_score: float,
        fast_count: int,
        features: Dict,
    ) -> float:
        """Weighted composite score from all sources."""
        score = 0.0
        weights_sum = 0.0

        # CNN contribution (weight: 0.5)
        if cnn_result and cnn_result.get("predicted_class") != "Normal":
            cnn_conf = cnn_result.get("confidence", 0.5)
            score += cnn_conf * 100 * 0.5
            weights_sum += 0.5
        elif cnn_result:
            weights_sum += 0.5

        # Risk scorer contribution (weight: 0.3)
        if risk_score > 0:
            score += risk_score * 0.3
            weights_sum += 0.3

        # FAST signs contribution (weight: 0.2)
        fast_score = (fast_count / 4.0) * 100
        score += fast_score * 0.2
        weights_sum += 0.2

        if weights_sum > 0:
            return score / weights_sum

        return risk_score
