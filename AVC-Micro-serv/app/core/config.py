"""
AVC / Stroke Prediction Microservice V3.1
==========================================
Configuration — Pydantic BaseSettings (.env)
3 classes: Normal / AVC_Ischemique / AVC_Hemorragique
3 datasets Kaggle (PNG/JPEG + CSV). No DICOM/NIfTI.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # --- Application ---
    app_name: str = "AVC Stroke Prediction Microservice"
    app_version: str = "3.1.0"
    debug: bool = False

    # --- Server ---
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # --- CNN Model Paths ---
    cnn_ischemic_model_path: str = "ml/saved_models/avc_cnn_ischemic.pth"
    cnn_hemorrhage_model_path: str = "ml/saved_models/avc_cnn_hemorrhage.pth"
    cnn_multiclass_model_path: str = "ml/saved_models/avc_cnn_multiclass.pth"
    cnn_onnx_model_path: str = "ml/saved_models/avc_cnn_multiclass.onnx"
    cnn_threshold: float = 0.60

    # --- CNN Configuration ---
    cnn_num_classes_binary: int = 2
    cnn_num_classes_multiclass: int = 3
    cnn_image_size: int = 224
    cnn_backbone: str = "efficientnet_b0"

    # --- Risk Scorer Model (Dataset 3 — tabular) ---
    risk_model_path: str = "ml/saved_models/avc_risk_scorer_xgboost.pkl"
    scaler_path: str = "ml/saved_models/scaler.pkl"
    encoder_path: str = "ml/saved_models/encoders.pkl"

    # --- Qwen2-VL ---
    qwen_model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    device: str = "cpu"

    # --- Data Paths (matching local structure) ---
    data_dir: str = "data"
    ischemic_data_dir: str = "data/AVC Ischémique + Normal"
    hemorrhagic_data_dir: str = "data/AVC Hémorragique/Original"
    tabular_data_path: str = "data/healthcare-dataset-stroke-data.csv"

    # --- Upload ---
    upload_dir: str = "uploads"
    max_upload_size_mb: int = 50

    # --- Clinical Thresholds ---
    low_confidence_threshold: float = 0.60
    urgent_risk_threshold: float = 70.0

    @property
    def avc_classes_binary_ischemic(self) -> list[str]:
        return ["Normal", "AVC_Ischemique"]

    @property
    def avc_classes_binary_hemorrhage(self) -> list[str]:
        return ["Normal", "AVC_Hemorragique"]

    @property
    def avc_classes_multiclass(self) -> list[str]:
        return ["Normal", "AVC_Ischemique", "AVC_Hemorragique"]

    @property
    def risk_feature_columns(self) -> list[str]:
        return [
            "gender", "age", "hypertension", "heart_disease",
            "ever_married", "work_type", "Residence_type",
            "avg_glucose_level", "bmi", "smoking_status",
        ]

    @property
    def numeric_features(self) -> list[str]:
        return ["age", "avg_glucose_level", "bmi"]

    @property
    def categorical_features(self) -> list[str]:
        return ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


settings = Settings()
