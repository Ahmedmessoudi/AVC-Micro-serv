"""
AVC Microservice V3.1 — Train CNN Multiclass (Datasets 1+2 merged)
===================================================================
Fine-tune EfficientNet-B3: Normal / AVC_Ischemique / AVC_Hemorragique
Colab GPU config: deep head, focal loss, mixup, two-phase training.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from cnn.dataset import MulticlassAVCDataset
from cnn.augmentation import get_train_transforms
from cnn.train import train_model
from loguru import logger
import torch


def main():
    ischemic_dir = "data/AVC Ischémique + Normal"
    hemorrhagic_dir = "data/AVC Hémorragique/Original"
    save_path = "ml/saved_models/avc_cnn_multiclass.pth"

    logger.info("=" * 60)
    logger.info("ÉTAPE C — CNN Multi-classes: Normal / Ischémique / Hémorragique")
    logger.info("=" * 60)

    transform = get_train_transforms(260)
    dataset = MulticlassAVCDataset(
        ischemic_dir=ischemic_dir,
        hemorrhagic_dir=hemorrhagic_dir,
        split="Train",
        transform=transform,
        max_normal_samples=900,
    )

    if len(dataset) == 0:
        logger.error("No images found in merged dataset")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train_model(
        dataset=dataset,
        num_classes=3,
        backbone="efficientnet_b3",
        freeze_blocks=4,
        batch_size=32,
        lr1=1e-4,
        lr2=1.5e-5,
        ep1=18,
        ep2=32,
        warmup=4,
        patience=14,
        mixup_alpha=0.3,
        focal_gamma=2.0,
        label_smoothing=0.05,
        boost_idx=1,
        boost_factor=2.0,
        save_path=save_path,
        device=device,
    )

    logger.info(f"Multiclass CNN saved: {save_path}")


if __name__ == "__main__":
    main()
