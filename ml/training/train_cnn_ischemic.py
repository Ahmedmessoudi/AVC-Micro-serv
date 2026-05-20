"""
AVC Microservice V3.1 — Train CNN Ischemic (Dataset 1)
=======================================================
Fine-tune EfficientNet-B2: Normal vs AVC_Ischemique
Colab GPU config: deep head, focal loss, mixup, two-phase training.
Data: data/AVC Ischémique + Normal/{Normal, Stroke}
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cnn.dataset import BinaryStrokeDataset
from cnn.augmentation import get_train_transforms
from cnn.train import train_model
from loguru import logger
import torch


def main():
    data_dir = "data/AVC Ischémique + Normal"
    save_path = "ml/saved_models/avc_cnn_ischemic.pth"

    logger.info("=" * 60)
    logger.info("ÉTAPE A — CNN Ischémique: Normal vs AVC_Ischemique")
    logger.info(f"Dataset: {data_dir}")
    logger.info("=" * 60)

    transform = get_train_transforms(260)
    dataset = BinaryStrokeDataset(root_dir=data_dir, transform=transform)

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
        focal_gamma=2.5,
        label_smoothing=0.05,
        boost_idx=1,
        boost_factor=1.8,
        save_path=save_path,
        device=device,
    )

    logger.info(f"Ischemic CNN saved: {save_path}")


if __name__ == "__main__":
    main()
