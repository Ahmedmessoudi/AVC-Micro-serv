"""
AVC Microservice V3.0 — CNN Dataset
=====================================
Multi-source dataset for AVC CT scan classification.

Supports the local data structure:
- data/AVC Ischémique + Normal/ → Normal/ + Stroke/ (binary)
- data/AVC Hémorragique/Original/ → Train/ + Test/ → Hemorrhage/ + Normal/
"""

import os
import random
from typing import Optional, Tuple, List
from PIL import Image
import numpy as np
from loguru import logger

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from torchvision import transforms
    HAS_TV = True
except ImportError:
    HAS_TV = False


def get_default_transforms(image_size: int = 224, is_train: bool = True):
    """Get image transforms for training or evaluation."""
    if not HAS_TV:
        return None
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


class BinaryStrokeDataset(Dataset):
    """
    Binary CT scan dataset: Normal vs Stroke.
    Loads from data/AVC Ischémique + Normal/{Normal, Stroke}
    """

    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.classes = ["Normal", "Stroke"]

        for label, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                logger.warning(f"Directory not found: {class_dir}")
                continue
            for root, _, files in os.walk(class_dir):
                for fname in files:
                    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append((os.path.join(root, fname), label))

        logger.info(f"BinaryStrokeDataset: {len(self.samples)} images from {root_dir}")
        for i, cls in enumerate(self.classes):
            count = sum(1 for _, l in self.samples if l == i)
            logger.info(f"  {cls}: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class HemorrhageDataset(Dataset):
    """
    Hemorrhage dataset: Normal vs Hemorrhage.
    Loads from data/AVC Hémorragique/Original/{Train,Test}/{Normal,Hemorrhage}
    """

    def __init__(self, root_dir: str, split: str = "Train", transform=None):
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.classes = ["Normal", "Hemorrhage"]

        for label, class_name in enumerate(self.classes):
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                logger.warning(f"Directory not found: {class_dir}")
                continue
            for root, _, files in os.walk(class_dir):
                for fname in files:
                    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append((os.path.join(root, fname), label))

        logger.info(f"HemorrhageDataset ({split}): {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


class MulticlassAVCDataset(Dataset):
    """
    Combined multi-class AVC dataset.
    Merges ischemic and hemorrhagic datasets into 3 classes:
      0 → Normal
      1 → AVC Ischémique (Stroke from ischemic dataset)
      2 → Hémorragie (from hemorrhagic dataset)

    Args:
        max_normal_samples: Optional cap for Normal class (training balance).
    """

    def __init__(
        self,
        ischemic_dir: str,
        hemorrhagic_dir: str,
        split: str = "Train",
        transform=None,
        max_normal_samples: Optional[int] = None,
    ):
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        self.classes = ["Normal", "AVC_Ischemique", "Hemorrhage"]

        normal_samples: List[Tuple[str, int]] = []

        # Normal from ischemic dataset
        normal_isch = os.path.join(ischemic_dir, "Normal")
        if os.path.isdir(normal_isch):
            for root, _, files in os.walk(normal_isch):
                for fname in files:
                    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        normal_samples.append((os.path.join(root, fname), 0))

        # Normal from hemorrhagic dataset
        normal_hem = os.path.join(hemorrhagic_dir, split, "Normal")
        if os.path.isdir(normal_hem):
            for root, _, files in os.walk(normal_hem):
                for fname in files:
                    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        normal_samples.append((os.path.join(root, fname), 0))

        if max_normal_samples is not None and len(normal_samples) > max_normal_samples:
            random.shuffle(normal_samples)
            normal_samples = normal_samples[:max_normal_samples]

        self.samples.extend(normal_samples)

        # Ischemic stroke
        stroke_dir = os.path.join(ischemic_dir, "Stroke")
        if os.path.isdir(stroke_dir):
            for root, _, files in os.walk(stroke_dir):
                for fname in files:
                    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append((os.path.join(root, fname), 1))

        # Hemorrhage
        hem_dir = os.path.join(hemorrhagic_dir, split, "Hemorrhage")
        if os.path.isdir(hem_dir):
            for root, _, files in os.walk(hem_dir):
                for fname in files:
                    if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        self.samples.append((os.path.join(root, fname), 2))

        logger.info(f"MulticlassAVCDataset: {len(self.samples)} images, {len(self.classes)} classes")
        for i, cls in enumerate(self.classes):
            count = sum(1 for _, l in self.samples if l == i)
            logger.info(f"  {cls}: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
