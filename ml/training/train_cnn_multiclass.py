"""
AVC Microservice V3.1 — Train CNN Multiclass (Datasets 1+2 merged)
===================================================================
Fine-tune EfficientNetB0: Normal / AVC_Ischemique / AVC_Hemorragique
Transfer learning from ischemic + hemorrhage binary models.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cnn.dataset import MulticlassAVCDataset
from cnn.augmentation import get_train_transforms
from cnn.train import train_model
from loguru import logger


def main():
    ischemic_dir = "data/AVC Ischémique + Normal"
    hemorrhagic_dir = "data/AVC Hémorragique/Original"
    save_path = "ml/saved_models/avc_cnn_multiclass.pth"

    logger.info("=" * 60)
    logger.info("ÉTAPE C — CNN Multi-classes: Normal / Ischémique / Hémorragique")
    logger.info("=" * 60)

    transform = get_train_transforms(224)
    dataset = MulticlassAVCDataset(
        ischemic_dir=ischemic_dir,
        hemorrhagic_dir=hemorrhagic_dir,
        split="Train",
        transform=transform,
    )

    if len(dataset) == 0:
        logger.error("No images found in merged dataset")
        return

    model = train_model(
        dataset=dataset,
        num_classes=3,
        backbone="efficientnet_b0",
        epochs=1,
        batch_size=32,
        lr=5e-5,
        save_path=save_path,
        device="cpu",
    )

    logger.info(f"Multiclass CNN saved: {save_path}")


if __name__ == "__main__":
    main()
