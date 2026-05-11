"""
AVC Microservice V3.1 — CNN Service
=====================================
Inference service for fine-tuned EfficientNetB0 CNN models.
Handles binary and multiclass AVC classification from CT scans (PNG/JPEG).
"""

import os
import numpy as np
from PIL import Image
from loguru import logger
from typing import Optional, Dict, Tuple
from app.core.config import settings
from app.utils.image_utils import preprocess_ct_scan, image_to_base64

try:
    import torch
    from cnn.model import load_model as load_cnn_model
    from cnn.grad_cam import GradCAM
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not installed — CNN service disabled")


class CNNService:
    """CNN inference for AVC detection on CT scans."""

    def __init__(self):
        self.multiclass_model = None
        self.grad_cam = None
        self.is_loaded = False
        self.class_names = settings.avc_classes_multiclass  # [Normal, AVC_Ischemique, AVC_Hemorragique]

    def load_models(self):
        """Load the multiclass CNN model (fine-tuned EfficientNetB0)."""
        if not HAS_TORCH:
            logger.warning("PyTorch unavailable — CNN not loaded")
            return

        model_path = settings.cnn_multiclass_model_path
        if os.path.exists(model_path):
            self.multiclass_model = load_cnn_model(
                model_path,
                num_classes=settings.cnn_num_classes_multiclass,
                backbone=settings.cnn_backbone,
                device=settings.device,
            )
            self.grad_cam = GradCAM(self.multiclass_model)
            self.is_loaded = True
            logger.info(f"CNN multiclass loaded: {model_path}")
        else:
            logger.warning(f"CNN model not found: {model_path} — train first")

    def predict(self, image: Image.Image, include_grad_cam: bool = True) -> Dict:
        """
        Run CNN inference on a CT scan image.

        Returns:
            Dict with predicted class, probabilities, and optional Grad-CAM.
        """
        if not self.is_loaded or self.multiclass_model is None:
            return {
                "predicted_class": "unknown",
                "binary_result": "unknown",
                "binary_confidence": 0.0,
                "multiclass_probabilities": {},
                "error": "CNN model not loaded",
            }

        # Preprocess
        img_array = preprocess_ct_scan(image, size=settings.cnn_image_size)
        input_tensor = torch.FloatTensor(img_array).unsqueeze(0).to(settings.device)

        # Inference
        with torch.no_grad():
            probs = self.multiclass_model.predict_proba(input_tensor)

        probs_np = probs.cpu().numpy()[0]
        predicted_idx = int(probs_np.argmax())
        predicted_class = self.class_names[predicted_idx]
        confidence = float(probs_np[predicted_idx])

        # Low confidence check
        if confidence < settings.low_confidence_threshold:
            predicted_class = "Indéterminé"

        # Binary result (Normal vs any Stroke)
        binary_stroke_prob = 1.0 - probs_np[0]
        binary_result = "Stroke" if binary_stroke_prob > 0.5 else "Normal"

        result = {
            "predicted_class": predicted_class,
            "binary_result": binary_result,
            "binary_confidence": float(max(binary_stroke_prob, probs_np[0])),
            "multiclass_probabilities": {
                name: round(float(probs_np[i]), 4) for i, name in enumerate(self.class_names)
            },
            "confidence": confidence,
        }

        # Grad-CAM
        if include_grad_cam and self.grad_cam and predicted_class != "Indéterminé":
            try:
                heatmap = self.grad_cam.generate(input_tensor, target_class=predicted_idx)
                overlay = self.grad_cam.overlay_on_image(image, heatmap)
                result["grad_cam_image"] = image_to_base64(overlay)
            except Exception as e:
                logger.warning(f"Grad-CAM failed: {e}")

        # CT findings text
        if predicted_class == "AVC_Ischemique":
            result["ct_findings"] = "Zone hypodense détectée — compatible avec AVC ischémique"
        elif predicted_class == "AVC_Hemorragique":
            result["ct_findings"] = "Zone hyperdense détectée — compatible avec AVC hémorragique"
        elif predicted_class == "Normal":
            result["ct_findings"] = "Pas d'anomalie significative détectée sur le CT cérébral"

        return result
