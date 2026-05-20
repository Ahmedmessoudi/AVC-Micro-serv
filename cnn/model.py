"""
AVC Microservice V3.1 — CNN Model Architecture
================================================
EfficientNet-based classifier for AVC detection on CT scans.

Updates (Colab GPU training):
- EfficientNet-B2/B3 backbones
- Deep classification head with stronger regularization
- Optional partial freezing of early blocks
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
    EfficientNet with deep classification head for AVC detection.

    Supports:
    - Binary: Normal (0) / Stroke (1)
    - Multi-class: Normal / AVC_Ischemique / AVC_Hemorragique
    """

    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "efficientnet_b2",
        pretrained: bool = True,
        freeze_blocks: int = 4,
    ):
        super().__init__()
        if not HAS_TIMM:
            raise ImportError("timm is required for CNN models: pip install timm")

        self.num_classes = num_classes
        self.backbone_name = backbone

        # Load pretrained backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        num_features = self.backbone.num_features

        # Deep classification head (GPU training config)
        self.head = nn.Sequential(
            nn.BatchNorm1d(num_features),
            nn.Dropout(p=0.45),
            nn.Linear(num_features, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(p=0.30),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(p=0.20),
            nn.Linear(256, num_classes),
        )
        self.classifier = self.head

        if freeze_blocks is not None and freeze_blocks > 0:
            self._freeze_backbone_blocks(freeze_blocks)

        logger.info(
            f"StrokeCNN initialized: {backbone} → {num_classes} classes ({num_features} features)"
        )

    def _freeze_backbone_blocks(self, freeze_blocks: int) -> None:
        """Freeze early backbone blocks for fast transfer learning."""
        frozen = [f"blocks.{i}" for i in range(freeze_blocks)]
        frozen += ["conv_stem", "bn1"]
        for name, param in self.backbone.named_parameters():
            if any(key in name for key in frozen):
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: image → class logits."""
        features = self.backbone(x)
        logits = self.head(features)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get class probabilities using softmax."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


    def unfreeze(self) -> None:
        """Unfreeze the full model for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True


def create_model(
    num_classes: int = 2,
    backbone: str = "efficientnet_b2",
    pretrained: bool = True,
    freeze_blocks: int = 4,
) -> StrokeCNN:
    """Factory function to create a StrokeCNN model."""
    return StrokeCNN(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
        freeze_blocks=freeze_blocks,
    )


def load_model(
    path: str,
    num_classes: int = 2,
    backbone: str = "efficientnet_b2",
    device: str = "cpu",
) -> StrokeCNN:
    """Load a trained StrokeCNN model from disk."""
    model = StrokeCNN(num_classes=num_classes, backbone=backbone, pretrained=False, freeze_blocks=0)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    logger.info(f"CNN model loaded: {path} ({num_classes} classes, device={device})")
    return model
