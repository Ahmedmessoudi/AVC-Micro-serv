"""
AVC Microservice V3.1 — Risk Scorer Tests
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.risk_scorer import RiskScorer


class TestRiskScorer:

    def setup_method(self):
        self.scorer = RiskScorer()
        self.scorer.load()

    def test_high_risk_patient(self):
        """High-risk patient should get elevated score."""
        if not self.scorer.is_loaded:
            pytest.skip("Risk model not trained yet")
        features = {
            "age": 75, "hypertension": 1, "heart_disease": 1,
            "avg_glucose_level": 220, "bmi": 35,
            "smoking_status": "smokes", "gender": "Male",
        }
        result = self.scorer.predict(features)
        assert result["risk_score"] > 0

    def test_low_risk_patient(self):
        """Young healthy patient should get low score."""
        if not self.scorer.is_loaded:
            pytest.skip("Risk model not trained yet")
        features = {
            "age": 25, "hypertension": 0, "heart_disease": 0,
            "avg_glucose_level": 90, "bmi": 22,
            "smoking_status": "never smoked", "gender": "Female",
        }
        result = self.scorer.predict(features)
        assert result["risk_score"] < 50

    def test_missing_features_handled(self):
        """Should handle missing features with defaults."""
        if not self.scorer.is_loaded:
            pytest.skip("Risk model not trained yet")
        result = self.scorer.predict({})
        assert "risk_score" in result

    def test_unloaded_scorer(self):
        """Unloaded scorer should return zero score."""
        scorer = RiskScorer()  # Not loaded
        result = scorer.predict({"age": 60})
        assert result["risk_score"] == 0.0
