"""
AVC Microservice V3.1 — CNN Evaluation
========================================
Metrics: accuracy, sensitivity, specificity, F1, ROC-AUC, confusion matrix.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from loguru import logger


def evaluate_model(model, dataset, class_names, batch_size=32, device="cpu"):
    """
    Evaluate a trained CNN model on a dataset.

    Returns dict with all medical-relevant metrics.
    Sensitivity (recall) is prioritized — missing a stroke is critical.
    """
    model.eval()
    model.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_probs = np.array(all_probs)
    num_classes = len(class_names)

    # Core metrics
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        ),
    }

    # ROC-AUC (OvR for multiclass)
    try:
        if num_classes == 2:
            results["roc_auc"] = roc_auc_score(y_true, y_probs[:, 1])
        else:
            results["roc_auc"] = roc_auc_score(y_true, y_probs, multi_class="ovr")
    except Exception:
        results["roc_auc"] = None

    # Per-class sensitivity (recall) — critical for AVC detection
    for i, name in enumerate(class_names):
        mask = y_true == i
        if mask.sum() > 0:
            correct = (y_pred[mask] == i).sum()
            results[f"sensitivity_{name}"] = float(correct / mask.sum())

    logger.info(f"Evaluation: Acc={results['accuracy']:.4f} F1={results['f1_macro']:.4f}")
    logger.info(f"\n{results['classification_report']}")

    return results
