"""
AVC Microservice V3.1 — NLP Service Tests
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services.nlp_service import NLPService


class TestNLPService:

    def setup_method(self):
        self.nlp = NLPService()

    def test_extract_age_french(self):
        features = self.nlp.extract_features("Je suis un homme de 62 ans.")
        assert features["age"] == 62.0
        assert features["gender"] == "Male"

    def test_extract_age_english(self):
        features = self.nlp.extract_features("I am a 45 years old woman.")
        assert features["age"] == 45.0
        assert features["gender"] == "Female"

    def test_extract_hypertension(self):
        features = self.nlp.extract_features("Le patient souffre d'hypertension.")
        assert features["hypertension"] == 1

    def test_extract_heart_disease(self):
        features = self.nlp.extract_features("Il a une maladie cardiaque.")
        assert features["heart_disease"] == 1

    def test_extract_atrial_fibrillation(self):
        features = self.nlp.extract_features("Fibrillation auriculaire chronique.")
        assert features["atrial_fibrillation"] is True
        assert features["heart_disease"] == 1

    def test_extract_smoking(self):
        features = self.nlp.extract_features("Je fume depuis 20 ans.")
        assert features["smoking_status"] == "smokes"

    def test_extract_former_smoker(self):
        features = self.nlp.extract_features("J'ai arrêté de fumer il y a 5 ans.")
        assert features["smoking_status"] == "formerly smoked"

    def test_extract_glucose(self):
        features = self.nlp.extract_features("Ma glycémie est de 228 mg/dL.")
        assert features["avg_glucose_level"] == 228.0

    def test_extract_bmi(self):
        features = self.nlp.extract_features("Mon IMC est de 36.6.")
        assert features["bmi"] == 36.6

    def test_extract_fast_signs(self):
        prompt = "Asymétrie faciale, hémiparésie bras droit, aphasie, début brutal."
        features = self.nlp.extract_features(prompt)
        assert features["facial_asymmetry"] is True
        assert features["arm_weakness"] is True
        assert features["speech_disorder"] is True
        assert features["sudden_onset"] is True

    def test_complex_french_prompt(self):
        prompt = (
            "Je suis un homme de 62 ans. "
            "Je souffre d'hypertension et de fibrillation auriculaire. "
            "Je fume depuis 20 ans et j'ai une paralysie du bras droit."
        )
        features = self.nlp.extract_features(prompt)
        assert features["age"] == 62.0
        assert features["gender"] == "Male"
        assert features["hypertension"] == 1
        assert features["atrial_fibrillation"] is True
        assert features["smoking_status"] == "smokes"
        assert features["arm_weakness"] is True

    def test_empty_prompt(self):
        features = self.nlp.extract_features("")
        assert features["age"] is None
        assert features["gender"] is None
