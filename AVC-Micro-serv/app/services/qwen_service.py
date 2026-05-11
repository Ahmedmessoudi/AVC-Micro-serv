"""
AVC Microservice V3.1 — Qwen2-VL Service
==========================================
Interface to Hugging Face Qwen2-VL for medical report analysis.
Lazy-loads model to avoid blocking startup if not available.
"""

import re
import json
from typing import Optional, Dict, List
from PIL import Image
from loguru import logger

try:
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("transformers not installed — VLM service disabled")

from app.core.config import settings


class QwenService:
    """Qwen2-VL Vision Language Model for medical document analysis."""

    def __init__(self):
        self.model = None
        self.processor = None
        self.is_loaded = False

    def load_model(self):
        """Lazy-load Qwen2-VL model."""
        if not HAS_TRANSFORMERS:
            logger.warning("transformers not available — VLM disabled")
            return
        try:
            logger.info(f"Loading Qwen2-VL: {settings.qwen_model_name}...")
            self.processor = AutoProcessor.from_pretrained(settings.qwen_model_name)
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                settings.qwen_model_name,
                device_map=settings.device,
                torch_dtype="auto",
            )
            self.is_loaded = True
            logger.info("Qwen2-VL loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Qwen2-VL: {e}")

    def analyze_image(self, image: Image.Image, prompt: str = None) -> str:
        """
        Analyze a medical image/document using Qwen2-VL.

        Returns generated text description.
        """
        if not self.is_loaded:
            return ""

        if prompt is None:
            prompt = (
                "Analyze this medical document. Extract all clinical values: "
                "age, gender, blood pressure, glucose level, cholesterol, BMI, "
                "medications, diagnoses. Return as structured JSON."
            )

        try:
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]}
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(settings.device)

            output_ids = self.model.generate(**inputs, max_new_tokens=512)
            generated = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]

            logger.debug(f"VLM output length: {len(generated)} chars")
            return generated
        except Exception as e:
            logger.error(f"VLM inference failed: {e}")
            return ""

    def extract_features_from_text(self, text: str) -> Dict:
        """
        Parse VLM output text into structured features.
        Tries JSON extraction first, falls back to regex.
        """
        if not text:
            return self._empty_features()

        # Try JSON extraction
        features = self._extract_json(text)
        if features:
            return self._normalize_features(features)

        # Fallback: regex extraction
        return self._regex_extract(text)

    def _extract_json(self, text: str) -> Optional[Dict]:
        """Extract JSON from VLM output."""
        json_pattern = r'\{[^{}]+\}'
        matches = re.findall(json_pattern, text, re.DOTALL)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
        return None

    def _regex_extract(self, text: str) -> Dict:
        """Regex fallback extraction from plain text."""
        features = self._empty_features()
        text_lower = text.lower()

        # Age
        m = re.search(r'age\s*:?\s*(\d+)', text_lower)
        if m:
            features["age"] = float(m.group(1))

        # Glucose
        m = re.search(r'glucose\s*:?\s*(\d+(?:\.\d+)?)', text_lower)
        if m:
            features["avg_glucose_level"] = float(m.group(1))

        # BMI
        m = re.search(r'bmi\s*:?\s*(\d+(?:\.\d+)?)', text_lower)
        if m:
            features["bmi"] = float(m.group(1))

        # Hypertension
        if "hypertension" in text_lower or "hta" in text_lower:
            features["hypertension"] = 1

        # Gender
        if any(w in text_lower for w in ["male", "homme", "masculin"]):
            features["gender"] = "Male"
        elif any(w in text_lower for w in ["female", "femme", "féminin"]):
            features["gender"] = "Female"

        return features

    def _normalize_features(self, raw: Dict) -> Dict:
        """Normalize raw VLM JSON output to standard feature format."""
        features = self._empty_features()

        features["age"] = raw.get("age", raw.get("Age"))
        features["gender"] = raw.get("gender", raw.get("Gender", raw.get("sex")))

        # Boolean normalization
        for key in ["hypertension", "heart_disease"]:
            val = raw.get(key, raw.get(key.replace("_", " "), 0))
            features[key] = 1 if val in (True, 1, "1", "yes", "oui") else 0

        # Glucose
        features["avg_glucose_level"] = raw.get("glucose", raw.get("avg_glucose_level",
                                                  raw.get("blood_sugar")))

        features["bmi"] = raw.get("bmi", raw.get("BMI"))

        # Smoking
        smoking = raw.get("smoking", raw.get("smoking_status"))
        if smoking in (True, 1, "yes", "oui"):
            features["smoking_status"] = "smokes"
        elif smoking in (False, 0, "no", "non"):
            features["smoking_status"] = "never smoked"
        elif isinstance(smoking, str):
            features["smoking_status"] = smoking

        return features

    @staticmethod
    def _empty_features() -> Dict:
        return {
            "age": None, "gender": None, "hypertension": 0,
            "heart_disease": 0, "avg_glucose_level": None,
            "bmi": None, "smoking_status": None,
        }
