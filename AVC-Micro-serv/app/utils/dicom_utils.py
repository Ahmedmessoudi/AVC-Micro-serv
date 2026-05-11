"""
AVC / Stroke Prediction Microservice V3.0
==========================================
DICOM Utilities — Reading DICOM medical images.

Handles:
- DICOM file reading using pydicom
- Hounsfield Unit (HU) windowing for brain CT
- Pixel array extraction and normalization
- Multi-slice volume handling

CT Brain Windowing:
- Brain window: WC=40, WW=80 → optimized for gray/white matter
- Subdural window: WC=75, WW=215 → for SDH/EDH detection
- Bone window: WC=600, WW=2800 → skull fractures
"""

import numpy as np
from PIL import Image
from loguru import logger
from typing import Optional, Tuple

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    logger.warning("pydicom not installed — DICOM reading disabled")


def read_dicom(path: str) -> Optional[np.ndarray]:
    """
    Read a DICOM file and return the pixel array.

    Applies rescale slope/intercept to get Hounsfield Units.

    Args:
        path: Path to .dcm file

    Returns:
        Pixel array in Hounsfield Units, or None if reading fails
    """
    if not HAS_PYDICOM:
        logger.error("pydicom not installed — cannot read DICOM files")
        return None

    try:
        ds = pydicom.dcmread(path)
        pixel_array = ds.pixel_array.astype(np.float32)

        # Apply rescale to get Hounsfield Units
        slope = getattr(ds, "RescaleSlope", 1.0)
        intercept = getattr(ds, "RescaleIntercept", 0.0)
        pixel_array = pixel_array * float(slope) + float(intercept)

        logger.debug(f"DICOM read: {path} | shape={pixel_array.shape} | HU range=[{pixel_array.min():.0f}, {pixel_array.max():.0f}]")
        return pixel_array

    except Exception as e:
        logger.error(f"Failed to read DICOM: {path} — {e}")
        return None


def apply_windowing(
    pixel_array: np.ndarray,
    window_center: float = 40.0,
    window_width: float = 80.0,
) -> np.ndarray:
    """
    Apply Hounsfield Unit windowing to a CT pixel array.

    Windowing maps a range of HU values to 0-255 for visualization.
    This is how radiologists view CT scans — different windows reveal
    different pathologies.

    Default: Brain window (WC=40, WW=80)
    - Shows gray/white matter contrast
    - Optimal for detecting ischemic hypodensities and hemorrhagic hyperdensities

    Args:
        pixel_array: Raw HU pixel array
        window_center: Center of the window (in HU)
        window_width: Width of the window (in HU)

    Returns:
        Windowed image as uint8 (0-255)
    """
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2

    windowed = np.clip(pixel_array, lower, upper)
    windowed = ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)

    return windowed


def dicom_to_pil(
    path: str,
    window_center: float = 40.0,
    window_width: float = 80.0,
) -> Optional[Image.Image]:
    """
    Convert a DICOM file to a PIL Image with brain windowing.

    Pipeline:
    1. Read DICOM → Hounsfield Units
    2. Apply brain window (WC=40, WW=80)
    3. Convert to RGB PIL Image

    Args:
        path: Path to .dcm file
        window_center: HU window center
        window_width: HU window width

    Returns:
        PIL Image in RGB mode, or None if conversion fails
    """
    pixel_array = read_dicom(path)
    if pixel_array is None:
        return None

    # Apply windowing
    windowed = apply_windowing(pixel_array, window_center, window_width)

    # Convert grayscale to RGB
    img = Image.fromarray(windowed, mode="L").convert("RGB")
    logger.debug(f"DICOM → PIL: {img.size}")
    return img


def get_dicom_metadata(path: str) -> dict:
    """
    Extract relevant metadata from a DICOM file.

    Returns patient demographics and scan parameters useful for
    clinical context (age, sex, slice thickness, etc.).
    """
    if not HAS_PYDICOM:
        return {"error": "pydicom not installed"}

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        return {
            "patient_id": str(getattr(ds, "PatientID", "N/A")),
            "patient_age": str(getattr(ds, "PatientAge", "N/A")),
            "patient_sex": str(getattr(ds, "PatientSex", "N/A")),
            "modality": str(getattr(ds, "Modality", "N/A")),
            "slice_thickness": float(getattr(ds, "SliceThickness", 0)),
            "rows": int(getattr(ds, "Rows", 0)),
            "columns": int(getattr(ds, "Columns", 0)),
            "study_description": str(getattr(ds, "StudyDescription", "N/A")),
        }
    except Exception as e:
        logger.error(f"Failed to read DICOM metadata: {e}")
        return {"error": str(e)}
