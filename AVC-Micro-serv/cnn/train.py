"""
AVC Microservice V3.1 — CNN Training Loop
==========================================
Fine-tuning EfficientNetB0 on CT scan datasets.
Supports binary (ischemic or hemorrhage) and multiclass training.
Uses class weighting + early stopping for medical robustness.
"""

import os
import sys
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from loguru import logger

from cnn.model import create_model


def compute_class_weights(dataset) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced datasets."""
    labels = [label for _, label in dataset]
    from collections import Counter
    counts = Counter(labels)
    total = len(labels)
    num_classes = len(counts)
    weights = []
    for i in range(num_classes):
        w = total / (num_classes * counts.get(i, 1))
        weights.append(w)
    return torch.FloatTensor(weights)


def train_model(
    dataset,
    num_classes: int = 2,
    backbone: str = "efficientnet_b0",
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-4,
    val_split: float = 0.2,
    save_path: str = "ml/saved_models/model.pth",
    device: str = "cpu",
):
    """
    Fine-tune EfficientNetB0 on a CT scan dataset.

    Uses:
    - ImageNet pretrained weights (transfer learning)
    - Class weighting for imbalanced data
    - Early stopping (patience=5)
    - ReduceLROnPlateau scheduler
    """
    # Split dataset
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Create model with pretrained backbone
    model = create_model(num_classes=num_classes, backbone=backbone, pretrained=True)
    model.to(device)

    # Class weights for imbalanced data
    class_weights = compute_class_weights(dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Only fine-tune classifier head (Linear layer) for ultra-fast CPU training
    # Freeze ALL early backbone layers
    for param in model.backbone.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5,
    )

    # Training loop with early stopping
    best_val_loss = float("inf")
    best_model_state = None
    patience = 5
    patience_counter = 0

    logger.info(f"Training: {num_classes} classes, {len(train_ds)} train, {len(val_ds)} val")
    logger.info(f"Class weights: {class_weights.tolist()}")

    for epoch in range(epochs):
        # --- Train phase ---
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()
            train_total += labels.size(0)

        # --- Validation phase ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += labels.size(0)

        train_loss /= train_total
        val_loss /= val_total
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total

        scheduler.step(val_loss)

        logger.info(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # Save best model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(best_model_state or model.state_dict(), save_path)
    logger.info(f"Model saved: {save_path}")

    return model
