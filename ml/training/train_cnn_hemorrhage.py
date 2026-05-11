"""
AVC Microservice V3.1 — Train CNN Hemorrhage (Dataset 2)
=========================================================
Fine-tune EfficientNetB0: Normal vs AVC_Hemorragique
Data: data/AVC Hémorragique/Original/{Train,Test}/{Normal,Hemorrhage}
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cnn.dataset import HemorrhageDataset
from cnn.augmentation import get_train_transforms
from cnn.train import train_model
from loguru import logger


def main():
    data_dir = "data/AVC Hémorragique/Original"
    save_path = "ml/saved_models/avc_cnn_hemorrhage.pth"

    logger.info("=" * 60)
    logger.info("ÉTAPE B — CNN Hémorragique: Normal vs AVC_Hemorragique")
    logger.info(f"Dataset: {data_dir}")
    logger.info("=" * 60)

    transform = get_train_transforms(224)
    dataset = HemorrhageDataset(root_dir=data_dir, split="Train", transform=transform)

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

    logger.info(f"Hemorrhage CNN saved: {save_path}")


if __name__ == "__main__":
    main()
