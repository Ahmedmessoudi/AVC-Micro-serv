"""
AVC Microservice V3.1 — Train Risk Scorer (Dataset 3 — Tabular)
================================================================
XGBoost risk scorer with SMOTE for AVC/AIT risk prediction.
Data: data/healthcare-dataset-stroke-data.csv
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from loguru import logger


def main():
    data_path = "data/healthcare-dataset-stroke-data.csv"
    save_dir = "ml/saved_models"
    os.makedirs(save_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("RISK SCORER — XGBoost AVC/AIT Risk Prediction")
    logger.info(f"Dataset: {data_path}")
    logger.info("=" * 60)

    # Load dataset
    df = pd.read_csv(data_path)
    logger.info(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Stroke distribution:\n{df['stroke'].value_counts()}")

    # --- Preprocessing ---
    # Drop id column
    df = df.drop(columns=["id"], errors="ignore")

    # Handle missing BMI
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df["bmi"] = df["bmi"].fillna(df["bmi"].median())

    # Remove 'Other' gender (very few samples)
    df = df[df["gender"] != "Other"]

    # Encode categorical features
    categorical_cols = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        logger.info(f"  Encoded {col}: {list(le.classes_)}")

    # Features and target
    feature_cols = [
        "gender", "age", "hypertension", "heart_disease",
        "ever_married", "work_type", "Residence_type",
        "avg_glucose_level", "bmi", "smoking_status",
    ]
    X = df[feature_cols].values
    y = df["stroke"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    # Scale numeric features
    scaler = StandardScaler()
    numeric_idx = [feature_cols.index(c) for c in ["age", "avg_glucose_level", "bmi"]]
    X_train[:, numeric_idx] = scaler.fit_transform(X_train[:, numeric_idx])
    X_test[:, numeric_idx] = scaler.transform(X_test[:, numeric_idx])

    # SMOTE oversampling (training data only)
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE: {np.bincount(y_train_sm)}")

    # --- Train multiple models, select best by F1 ---
    models = {
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=len(y_train[y_train == 0]) / max(len(y_train[y_train == 1]), 1),
            use_label_encoder=False, eval_metric="logloss", random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=42,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42,
        ),
    }

    best_model_name, best_f1, best_model = None, 0, None

    for name, model in models.items():
        model.fit(X_train_sm, y_train_sm)
        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)
        logger.info(f"\n{'='*40}\n{name} — F1: {f1:.4f}\n{report}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model

    logger.info(f"\nBest model: {best_model_name} (F1={best_f1:.4f})")

    # Save artifacts
    joblib.dump(best_model, os.path.join(save_dir, "avc_risk_scorer_xgboost.pkl"))
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(save_dir, "encoders.pkl"))

    logger.info(f"Saved: risk model, scaler, encoders → {save_dir}/")


if __name__ == "__main__":
    main()
