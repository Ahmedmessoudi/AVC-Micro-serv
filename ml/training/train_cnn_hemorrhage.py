"""
AVC Microservice V3.1 — Train CNN Hemorrhage (Dataset 2)
=========================================================
Fine-tune EfficientNet-B2: Normal vs AVC_Hemorragique
Colab GPU config: deep head, focal loss, mixup, two-phase training.
Data: data/AVC Hémorragique/Original/{Train,Test}/{Normal,Hemorrhage}
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cnn.dataset import HemorrhageDataset
from cnn.augmentation import get_train_transforms
from cnn.train import train_model
from loguru import logger
import torch


def main():
    data_dir = "data/AVC Hémorragique/Original"
    save_path = "ml/saved_models/avc_cnn_hemorrhage.pth"

    logger.info("=" * 60)
    logger.info("ÉTAPE B — CNN Hémorragique: Normal vs AVC_Hemorragique")
    logger.info(f"Dataset: {data_dir}")
    logger.info("=" * 60)

    transform = get_train_transforms(260)
    dataset = HemorrhageDataset(root_dir=data_dir, split="Train", transform=transform)

    if len(dataset) == 0:
        logger.error(f"No images found in {data_dir}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_model(
        dataset=dataset,
        num_classes=2,
        backbone="efficientnet_b2",
        freeze_blocks=4,
        batch_size=64,
        lr1=1.5e-4,
        lr2=2e-5,
        ep1=15,
        ep2=30,
        warmup=3,
        patience=12,
        mixup_alpha=0.2,
        focal_gamma=2.0,
        label_smoothing=0.05,
        boost_idx=1,
        boost_factor=1.5,
        save_path=save_path,
        device=device,
    )

    logger.info(f"Hemorrhage CNN saved: {save_path}")


if __name__ == "__main__":
    main()
