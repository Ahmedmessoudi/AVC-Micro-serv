"""
AVC Microservice V3.1 — Evaluate All Models
=============================================
Comprehensive evaluation of ischemic CNN, hemorrhage CNN, multiclass CNN, and risk scorer.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from loguru import logger

try:
    import torch
    from cnn.model import load_model
    from cnn.dataset import BinaryStrokeDataset, HemorrhageDataset, MulticlassAVCDataset
    from cnn.augmentation import get_val_transforms
    from cnn.evaluate import evaluate_model
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def eval_cnn_models():
    """Evaluate all CNN models if torch is available."""
    if not HAS_TORCH:
        logger.warning("PyTorch not installed — skipping CNN evaluation")
        return

    val_transform = get_val_transforms(260)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Ischemic CNN
    if os.path.exists("ml/saved_models/avc_cnn_ischemic.pth"):
        logger.info("\n" + "=" * 50 + "\nISCHEMIC CNN EVALUATION\n" + "=" * 50)
        model = load_model(
            "ml/saved_models/avc_cnn_ischemic.pth",
            num_classes=2,
            backbone="efficientnet_b2",
            device=device,
        )
        dataset = BinaryStrokeDataset("data/AVC Ischémique + Normal", transform=val_transform)
        if len(dataset) > 0:
            evaluate_model(model, dataset, ["Normal", "AVC_Ischemique"])

    # Hemorrhage CNN
    if os.path.exists("ml/saved_models/avc_cnn_hemorrhage.pth"):
        logger.info("\n" + "=" * 50 + "\nHEMORRHAGE CNN EVALUATION\n" + "=" * 50)
        model = load_model(
            "ml/saved_models/avc_cnn_hemorrhage.pth",
            num_classes=2,
            backbone="efficientnet_b2",
            device=device,
        )
        dataset = HemorrhageDataset("data/AVC Hémorragique/Original", split="Test", transform=val_transform)
        if len(dataset) > 0:
            evaluate_model(model, dataset, ["Normal", "AVC_Hemorragique"])

    # Multiclass CNN
    if os.path.exists("ml/saved_models/avc_cnn_multiclass.pth"):
        logger.info("\n" + "=" * 50 + "\nMULTICLASS CNN EVALUATION\n" + "=" * 50)
        model = load_model(
            "ml/saved_models/avc_cnn_multiclass.pth",
            num_classes=3,
            backbone="efficientnet_b3",
            device=device,
        )
        dataset = MulticlassAVCDataset(
            "data/AVC Ischémique + Normal",
            "data/AVC Hémorragique/Original",
            split="Test",
            transform=val_transform,
        )
        if len(dataset) > 0:
            evaluate_model(model, dataset, ["Normal", "AVC_Ischemique", "AVC_Hemorragique"])


def eval_risk_scorer():
    """Evaluate the tabular risk scorer."""
    model_path = "ml/saved_models/avc_risk_scorer_xgboost.pkl"
    if not os.path.exists(model_path):
        logger.warning("Risk scorer not found — skipping")
        return

    logger.info("\n" + "=" * 50 + "\nRISK SCORER EVALUATION\n" + "=" * 50)

    model = joblib.load(model_path)
    scaler = joblib.load("ml/saved_models/scaler.pkl")
    encoders = joblib.load("ml/saved_models/encoders.pkl")

    df = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    df = df.drop(columns=["id"], errors="ignore")
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce").fillna(df["bmi"].median())
    df = df[df["gender"] != "Other"]

    for col, le in encoders.items():
        df[col] = le.transform(df[col].astype(str))

    feature_cols = [
        "gender", "age", "hypertension", "heart_disease",
        "ever_married", "work_type", "Residence_type",
        "avg_glucose_level", "bmi", "smoking_status",
    ]
    X = df[feature_cols].values
    y = df["stroke"].values
    numeric_idx = [feature_cols.index(c) for c in ["age", "avg_glucose_level", "bmi"]]
    X[:, numeric_idx] = scaler.transform(X[:, numeric_idx])

    y_pred = model.predict(X)
    logger.info(f"F1: {f1_score(y, y_pred):.4f}")
    logger.info(f"\n{classification_report(y, y_pred, zero_division=0)}")


def main():
    eval_cnn_models()
    eval_risk_scorer()


if __name__ == "__main__":
    main()
