"""
AVC Microservice V3.0 — CNN Model Architecture
================================================
EfficientNetB0-based classifier for AVC detection on CT scans.

Why EfficientNetB0?
- Best accuracy/efficiency trade-off for medical imaging
- Small enough for CPU inference (~5M params)
- ImageNet pretrained features transfer well to CT scans
- Compound scaling optimizes depth, width, and resolution together
"""

import torch
import torch.nn as nn
from loguru import logger

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    logger.warning("timm not installed — CNN model unavailable")


class StrokeCNN(nn.Module):
    """
    EfficientNetB0 with custom classification head for AVC detection.

    Supports:
    - Binary: Normal (0) / Stroke (1)
    - Multi-class: Normal / AVC_Ischemique / IPH / SAH / SDH_EDH
    """

    def __init__(self, num_classes: int = 2, backbone: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        if not HAS_TIMM:
            raise ImportError("timm is required for CNN models: pip install timm")

        self.num_classes = num_classes
        self.backbone_name = backbone

        # Load pretrained backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        num_features = self.backbone.num_features

        # Custom classification head simplifiée (Allégée pour CPU)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, num_classes)
        )

        logger.info(f"StrokeCNN initialized: {backbone} → {num_classes} classes ({num_features} features)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: image → class logits."""
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities using softmax."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


def create_model(num_classes: int = 2, backbone: str = "efficientnet_b0", pretrained: bool = True) -> StrokeCNN:
    """Factory function to create a StrokeCNN model."""
    return StrokeCNN(num_classes=num_classes, backbone=backbone, pretrained=pretrained)


def load_model(path: str, num_classes: int = 2, backbone: str = "efficientnet_b0", device: str = "cpu") -> StrokeCNN:
    """Load a trained StrokeCNN model from disk."""
    model = StrokeCNN(num_classes=num_classes, backbone=backbone, pretrained=False)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    logger.info(f"CNN model loaded: {path} ({num_classes} classes, device={device})")
    return model
