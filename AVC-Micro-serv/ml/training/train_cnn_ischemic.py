"""
AVC Microservice V3.1 — Train CNN Ischemic (Dataset 1)
=======================================================
Fine-tune EfficientNetB0: Normal vs AVC_Ischemique
Data: data/AVC Ischémique + Normal/{Normal, Stroke}
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cnn.dataset import BinaryStrokeDataset
from cnn.augmentation import get_train_transforms
from cnn.train import train_model
from loguru import logger


def main():
    data_dir = "data/AVC Ischémique + Normal"
    save_path = "ml/saved_models/avc_cnn_ischemic.pth"

    logger.info("=" * 60)
    logger.info("ÉTAPE A — CNN Ischémique: Normal vs AVC_Ischemique")
    logger.info(f"Dataset: {data_dir}")
    logger.info("=" * 60)

    transform = get_train_transforms(224)
    dataset = BinaryStrokeDataset(root_dir=data_dir, transform=transform)

    if len(dataset) == 0:
        logger.error(f"No images found in {data_dir}")
        return

    model = train_model(
        dataset=dataset,
        num_classes=2,
        backbone="efficientnet_b0",
        epochs=1,
        batch_size=32,
        lr=1e-4,
        save_path=save_path,
        device="cpu",
    )

    logger.info(f"Ischemic CNN saved: {save_path}")


if __name__ == "__main__":
    main()
