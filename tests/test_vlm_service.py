"""
AVC Microservice V3.1 — VLM Service Tests
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.qwen_service import QwenService


class TestQwenService:

    def setup_method(self):
        self.qwen = QwenService()

    def test_initialization(self):
        assert self.qwen.is_loaded is False

    def test_extract_features_from_json_text(self):
        vlm_output = '{"age": 65, "glucose": 190, "hypertension": true, "bmi": 28.5}'
        features = self.qwen.extract_features_from_text(vlm_output)
        assert features["age"] == 65
        assert features["avg_glucose_level"] == 190
        assert features["hypertension"] == 1
        assert features["bmi"] == 28.5

    def test_extract_features_from_plain_text(self):
        vlm_output = "The patient is age: 72, glucose: 210, has hypertension."
        features = self.qwen.extract_features_from_text(vlm_output)
        assert features["age"] == 72.0
        assert features["avg_glucose_level"] == 210.0
        assert features["hypertension"] == 1

    def test_normalize_features(self):
        raw = {"age": 65, "gender": "Male", "hypertension": True, "heart_disease": False,
               "glucose": 190, "bmi": 28.5, "smoking": True}
        normalized = self.qwen._normalize_features(raw)
        assert normalized["hypertension"] == 1
        assert normalized["heart_disease"] == 0
        assert normalized["avg_glucose_level"] == 190
        assert normalized["smoking_status"] == "smokes"

    def test_empty_text_extraction(self):
        features = self.qwen.extract_features_from_text("")
        assert features["age"] is None
        assert features["hypertension"] == 0
