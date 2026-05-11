"""
AVC Microservice V3.1 — Fusion Service Tests
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.fusion_service import FusionService


class TestFusionService:

    def setup_method(self):
        self.fusion = FusionService()

    def test_merge_nlp_only(self):
        nlp = {"age": 62, "gender": "Male", "hypertension": 1}
        merged = self.fusion.merge_features(nlp_features=nlp)
        assert merged["age"] == 62
        assert merged["gender"] == "Male"
        assert merged["hypertension"] == 1

    def test_vlm_overrides_nlp(self):
        nlp = {"age": 62}
        vlm = {"age": 65}
        merged = self.fusion.merge_features(nlp, vlm)
        assert merged["age"] == 65

    def test_defaults_for_missing(self):
        merged = self.fusion.merge_features()
        assert merged["age"] == 43.0
        assert merged["gender"] == "Male"

    def test_fusion_cnn_stroke(self):
        cnn = {"predicted_class": "AVC_Ischemique", "confidence": 0.85}
        result = self.fusion.compute_fusion_score(cnn_result=cnn, risk_score=60)
        assert result["avc_type"] == "AVC_Ischemique"
        assert result["composite_score"] > 0

    def test_ait_detection(self):
        """CNN Normal + high risk + FAST signs → AIT suspect."""
        cnn = {"predicted_class": "Normal", "confidence": 0.9}
        features = {
            "facial_asymmetry": True, "arm_weakness": True,
            "speech_disorder": True, "sudden_onset": False,
        }
        result = self.fusion.compute_fusion_score(
            cnn_result=cnn, risk_score=70, merged_features=features
        )
        assert result["avc_type"] == "AIT_Suspect"

    def test_ischemic_vs_hemorrhage_separation(self):
        """Ischemic and hemorrhage should have distinct scores."""
        cnn_isch = {"predicted_class": "AVC_Ischemique", "confidence": 0.8}
        cnn_hem = {"predicted_class": "AVC_Hemorragique", "confidence": 0.8}
        r1 = self.fusion.compute_fusion_score(cnn_result=cnn_isch)
        r2 = self.fusion.compute_fusion_score(cnn_result=cnn_hem)
        assert r1["avc_type"] != r2["avc_type"]

    def test_risk_levels_thresholds(self):
        from app.utils.medical_helpers import get_risk_level
        assert get_risk_level(10) == "Très faible"
        assert get_risk_level(30) == "Faible"
        assert get_risk_level(50) == "Modéré"
        assert get_risk_level(70) == "Élevé"
        assert get_risk_level(90) == "Très élevé"

    def test_fast_signs_boost(self):
        features = {
            "facial_asymmetry": True, "arm_weakness": True,
            "speech_disorder": True, "sudden_onset": True,
        }
        result = self.fusion.compute_fusion_score(merged_features=features)
        assert result["composite_score"] >= 80
