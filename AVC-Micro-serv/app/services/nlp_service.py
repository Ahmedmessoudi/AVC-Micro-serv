"""
AVC Microservice V3.1 — NLP Service
=====================================
Regex + keyword extraction for AVC risk factors from medical prompts.
Bilingual FR/EN. Extracts FAST signs for AVC urgency detection.
"""

import re
from typing import Dict, Optional
from loguru import logger

try:
    from langdetect import detect as detect_lang
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False


class NLPService:
    """Extract AVC risk factors from free-text medical prompts."""

    def __init__(self):
        logger.info("NLP Service initialized")

    def extract_features(self, text: str) -> Dict:
        """
        Extract structured features from a medical prompt.

        Returns dict with: age, gender, hypertension, heart_disease,
        smoking_status, avg_glucose_level, bmi, FAST signs, etc.
        """
        if not text or not text.strip():
            return self._empty_features()

        text_lower = text.lower()
        features = self._empty_features()

        # Language detection
        lang = self._detect_language(text)

        # Age
        features["age"] = self._extract_age(text_lower)

        # Gender
        features["gender"] = self._extract_gender(text_lower, lang)

        # Hypertension
        if self._match_any(text_lower, [
            "hypertension", "hta", "tension artérielle élevée", "haute pression",
            "high blood pressure", "bp elevated", "hypertendu",
        ]):
            features["hypertension"] = 1

        # Heart disease
        if self._match_any(text_lower, [
            "maladie cardiaque", "cardiopathie", "insuffisance cardiaque",
            "heart disease", "cardiac", "cardiaque", "fibrillation",
            "arythmie", "arrhythmia", "coronarien", "coronary",
            "douleurs thoraciques", "chest pain", "angine", "angina",
        ]):
            features["heart_disease"] = 1

        # Atrial fibrillation (major stroke risk)
        if self._match_any(text_lower, [
            "fibrillation auriculaire", "fibrillation atriale", "fa ",
            "atrial fibrillation", "afib", "a-fib",
        ]):
            features["atrial_fibrillation"] = True
            features["heart_disease"] = 1

        # Smoking
        features["smoking_status"] = self._extract_smoking(text_lower, lang)

        # Glucose
        features["avg_glucose_level"] = self._extract_glucose(text_lower)

        # BMI
        features["bmi"] = self._extract_bmi(text_lower)

        # Marriage status
        if self._match_any(text_lower, ["marié", "married", "époux", "épouse", "conjoint"]):
            features["ever_married"] = "Yes"
        elif self._match_any(text_lower, ["célibataire", "single", "unmarried"]):
            features["ever_married"] = "No"

        # FAST signs — critical for AVC urgency
        features.update(self._extract_fast_signs(text_lower, lang))

        logger.debug(f"NLP extracted: {features}")
        return features

    def _empty_features(self) -> Dict:
        return {
            "age": None, "gender": None, "hypertension": 0,
            "heart_disease": 0, "ever_married": None, "work_type": None,
            "Residence_type": None, "avg_glucose_level": None, "bmi": None,
            "smoking_status": None, "atrial_fibrillation": False,
            "facial_asymmetry": False, "arm_weakness": False,
            "speech_disorder": False, "sudden_onset": False,
        }

    def _detect_language(self, text: str) -> str:
        if HAS_LANGDETECT:
            try:
                return detect_lang(text)
            except Exception:
                pass
        # Heuristic fallback
        fr_markers = ["je ", "le ", "un ", "une ", "est ", "des ", "les "]
        if any(m in text.lower() for m in fr_markers):
            return "fr"
        return "en"

    def _extract_age(self, text: str) -> Optional[float]:
        patterns = [
            r"(\d{1,3})\s*ans",
            r"age[d]?\s*:?\s*(\d{1,3})",
            r"(\d{1,3})\s*years?\s*old",
            r"(\d{1,3})\s*yo\b",
            r"patient\w*\s+de\s+(\d{1,3})\s*ans",
        ]
        for p in patterns:
            m = re.search(p, text)
            if m:
                age = float(m.group(1))
                if 1 <= age <= 120:
                    return age
        return None

    def _extract_gender(self, text: str, lang: str) -> Optional[str]:
        male = ["homme", "masculin", "male", "man", "garçon", "monsieur", "mr"]
        female = ["femme", "féminin", "female", "woman", "fille", "madame", "mme", "mrs"]
        if self._match_any(text, male):
            return "Male"
        if self._match_any(text, female):
            return "Female"
        return None

    def _extract_smoking(self, text: str, lang: str) -> Optional[str]:
        if self._match_any(text, [
            "ancien fumeur", "ex-fumeur", "arrêté de fumer", "stopped smoking",
            "former smoker", "formerly smoked", "quit smoking", "ex smoker",
        ]):
            return "formerly smoked"
        if self._match_any(text, [
            "fumeur", "fume", "tabac", "cigarette", "smokes", "smoker",
            "smoking", "je fume", "tabagisme",
        ]):
            return "smokes"
        if self._match_any(text, [
            "non fumeur", "ne fume pas", "never smoked", "non-smoker",
            "jamais fumé",
        ]):
            return "never smoked"
        return None

    def _extract_glucose(self, text: str) -> Optional[float]:
        patterns = [
            r"glyc[ée]mie\s*:?\s*(\d+(?:\.\d+)?)",
            r"glucose\s*:?\s*(\d+(?:\.\d+)?)",
            r"blood\s*sugar\s*:?\s*(\d+(?:\.\d+)?)",
            r"(\d+(?:\.\d+)?)\s*mg/dl",
            r"(\d+(?:\.\d+)?)\s*g/l",
        ]
        for p in patterns:
            m = re.search(p, text)
            if m:
                val = float(m.group(1))
                if val < 10:  # Likely g/L, convert to mg/dL
                    val *= 100
                if 30 <= val <= 500:
                    return val
        return None

    def _extract_bmi(self, text: str) -> Optional[float]:
        patterns = [
            r"(?:imc|bmi).*?(\d+(?:\.\d+)?)",
            r"body\s*mass\s*index.*?(\d+(?:\.\d+)?)",
        ]
        for p in patterns:
            m = re.search(p, text)
            if m:
                val = float(m.group(1))
                if 10 <= val <= 80:
                    return val
        return None

    def _extract_fast_signs(self, text: str, lang: str) -> Dict:
        """Extract FAST signs — Face, Arm, Speech, Time."""
        signs = {}

        # Face — facial asymmetry
        signs["facial_asymmetry"] = self._match_any(text, [
            "asymétrie faciale", "visage tombant", "déviation", "paralysie faciale",
            "facial droop", "facial asymmetry", "face drooping",
        ])

        # Arm — weakness
        signs["arm_weakness"] = self._match_any(text, [
            "hémiplégie", "hémiparésie", "paralysie bras", "faiblesse bras",
            "arm weakness", "hemiplegia", "hemiparesis", "paralysie",
            "ne peut pas lever le bras",
        ])

        # Speech — disorder
        signs["speech_disorder"] = self._match_any(text, [
            "aphasie", "dysarthrie", "trouble parole", "difficulté parler",
            "speech difficulty", "slurred speech", "aphasia", "dysarthria",
            "ne peut pas parler", "parole incompréhensible",
        ])

        # Time — sudden onset
        signs["sudden_onset"] = self._match_any(text, [
            "brutal", "soudain", "il y a quelques heures", "ce matin",
            "sudden onset", "suddenly", "just started", "minutes ago",
            "vient de commencer", "début brutal",
        ])

        return signs

    @staticmethod
    def _match_any(text: str, keywords: list) -> bool:
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw.strip()) + r'\b', text):
                return True
        return False
