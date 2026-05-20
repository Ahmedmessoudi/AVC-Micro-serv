"""
AVC Microservice V3.1 — CNN Training Loop
==========================================
Fine-tuning EfficientNet on CT scan datasets.
Two-phase training (head then full), focal loss, mixup, weighted sampling.
"""

import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from typing import Optional
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from cnn.model import create_model


def _get_labels(dataset) -> list:
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        return [label for _, label in samples]
    labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        labels.append(label)
    return labels


class FocalLoss(nn.Module):
    """Focal Loss for imbalanced medical datasets."""

    def __init__(self, alpha=None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.alpha,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def class_weights_focal(
    labels: list,
    num_classes: int,
    boost_idx: Optional[int] = None,
    boost: float = 1.0,
) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    weights = len(labels) / (num_classes * torch.clamp(counts, min=1.0))
    if boost_idx is not None:
        weights[boost_idx] *= boost
    return weights


def _make_sampler(labels: list, num_classes: int) -> WeightedRandomSampler:
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    class_weights = 1.0 / torch.clamp(counts, min=1.0)
    sample_weights = [class_weights[l].item() for l in labels]
    return WeightedRandomSampler(torch.DoubleTensor(sample_weights), len(labels), replacement=True)


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """Mixup augmentation."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    idx = torch.randperm(x.size(0), device=x.device)
    mixed = lam * x + (1 - lam) * x[idx]
    return mixed, y, y[idx], lam


def mixup_criterion(criterion, pred, ya, yb, lam):
    return lam * criterion(pred, ya) + (1 - lam) * criterion(pred, yb)


def train_model(
    dataset,
    num_classes: int = 2,
    backbone: str = "efficientnet_b2",
    freeze_blocks: int = 4,
    batch_size: int = 64,
    val_split: float = 0.2,
    lr1: float = 1.5e-4,
    lr2: float = 2e-5,
    ep1: int = 15,
    ep2: int = 30,
    warmup: int = 3,
    patience: int = 12,
    mixup_alpha: float = 0.2,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05,
    boost_idx: Optional[int] = None,
    boost_factor: float = 1.0,
    save_path: str = "ml/saved_models/model.pth",
    device: str = "cpu",
):
    """Train EfficientNet with two-phase fine-tuning and focal loss."""
    labels = _get_labels(dataset)
    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_split,
        stratify=labels,
        random_state=42,
    )

    train_labels = [labels[i] for i in train_idx]

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)

    sampler = _make_sampler(train_labels, num_classes)
    pin_memory = device != "cpu"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin_memory
    )

    model = create_model(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=True,
        freeze_blocks=freeze_blocks,
    ).to(device)

    class_weights = class_weights_focal(
        train_labels,
        num_classes,
        boost_idx=boost_idx,
        boost=boost_factor,
    ).to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=focal_gamma, label_smoothing=label_smoothing)

    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr1,
        weight_decay=2e-4,
    )

    def warmup_fn(ep):
        return (ep + 1) / warmup if ep < warmup else 1.0

    sched_warm = torch.optim.lr_scheduler.LambdaLR(opt, warmup_fn)
    sched_cos1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(ep1 - warmup, 1), eta_min=1e-6
    )
    sched_cos2 = None

    best_f1 = -1.0
    best_state = None
    pat = 0

    total_epochs = ep1 + ep2
    logger.info(
        f"Training: {num_classes} classes | train={len(train_ds)} | val={len(val_ds)}"
    )
    logger.info(f"Focal class weights: {class_weights.detach().cpu().tolist()}")

    for epoch in range(total_epochs):
        if epoch == ep1:
            model.unfreeze()
            opt = torch.optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": lr2 * 0.1},
                    {"params": model.head.parameters(), "lr": lr2},
                ],
                weight_decay=2e-4,
            )
            sched_cos2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=ep2, eta_min=1e-7
            )
            pat = 0
            logger.info(
                f"Phase 2: full fine-tuning (backbone LR={lr2*0.1:.0e}, head LR={lr2:.0e})"
            )

        use_mixup = epoch >= ep1 and mixup_alpha > 0

        # --- Train ---
        model.train()
        train_loss, train_correct, train_total = 0.0, 0.0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()

            if use_mixup:
                images, ya, yb, lam = mixup_data(images, labels, mixup_alpha)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, ya, yb, lam)
                preds = outputs.argmax(1)
                train_correct += (
                    lam * (preds == ya).float() + (1 - lam) * (preds == yb).float()
                ).sum().item()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                train_correct += (outputs.argmax(1) == labels).sum().item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            train_loss += loss.item() * images.size(0)
            train_total += labels.size(0)

        # --- Validation ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        train_loss /= max(train_total, 1)
        val_loss /= max(val_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)
        val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        if epoch < ep1:
            (sched_warm if epoch < warmup else sched_cos1).step()
        elif sched_cos2:
            sched_cos2.step()

        phase = "HEAD" if epoch < ep1 else "FULL"
        cur_lr = opt.param_groups[-1]["lr"]
        logger.info(
            f"Epoch {epoch+1}/{total_epochs} | {phase} | LR {cur_lr:.2e} | "
            f"Train {train_loss:.4f}/{train_acc:.4f} | "
            f"Val {val_loss:.4f}/{val_acc:.4f} | F1 {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            pat = 0
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(best_state, save_path)
        else:
            pat += 1
            if pat >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(f"Model saved: {save_path}")

    return model
