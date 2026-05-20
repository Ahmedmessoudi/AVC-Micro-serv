"""
AVC / Stroke Prediction Microservice V3.0
==========================================
Image Utilities — CT scan preprocessing for CNN inference.

Handles:
- Resize to 260×260 (EfficientNet-B2/B3 input)
- Normalization (ImageNet mean/std)
- CLAHE contrast enhancement for CT scans
- Grayscale to RGB conversion
"""

import io
import base64
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from loguru import logger

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    logger.warning("opencv-python not installed — CLAHE enhancement disabled")


# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Default CT scan image size for EfficientNet-B2/B3
DEFAULT_SIZE = 260


def load_image(path: str) -> Image.Image:
    """
    Load an image from disk and convert to RGB.

    Args:
        path: Path to image file (JPG, PNG, BMP, TIFF, WEBP)

    Returns:
        PIL Image in RGB mode
    """
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    logger.debug(f"Loaded image: {path} ({img.size})")
    return img


def resize_image(image: Image.Image, size: int = DEFAULT_SIZE) -> Image.Image:
    """
    Resize image to square dimensions for CNN input.

    Uses LANCZOS resampling for high-quality downscaling.
    """
    return image.resize((size, size), Image.LANCZOS)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to CT scan.

    CLAHE enhances local contrast, making subtle stroke lesions more visible.
    This is critical for:
    - Ischemic strokes: subtle hypodensities that are hard to see on raw CT
    - Hemorrhagic strokes: differentiating fresh vs old blood

    Args:
        image: Input image as numpy array (H, W, 3) or (H, W)
        clip_limit: Contrast limiting parameter
        grid_size: Size of grid for histogram equalization

    Returns:
        CLAHE-enhanced image as numpy array
    """
    if not HAS_CV2:
        return image

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))

    if len(image.shape) == 3:
        # Convert to LAB, apply CLAHE to L channel only
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        return clahe.apply(image)


def normalize_for_model(image: np.ndarray) -> np.ndarray:
    """
    Normalize image using ImageNet mean/std for pretrained EfficientNet.

    Args:
        image: Input image as numpy array (H, W, 3), values 0-255

    Returns:
        Normalized image as float32 array (C, H, W)
    """
    img = image.astype(np.float32) / 255.0

    # Normalize each channel
    for c in range(3):
        img[:, :, c] = (img[:, :, c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]

    # HWC → CHW (PyTorch format)
    img = np.transpose(img, (2, 0, 1))
    return img


def preprocess_ct_scan(
    image: Image.Image,
    size: int = DEFAULT_SIZE,
    apply_contrast: bool = True,
) -> np.ndarray:
    """
    Full preprocessing pipeline for a CT scan image.

    Steps:
    1. Resize to (size × size)
    2. Apply CLAHE contrast enhancement (optional)
    3. Normalize with ImageNet mean/std
    4. Convert to CHW float32 tensor format

    Args:
        image: PIL Image (any mode)
        size: Target size for CNN input
        apply_contrast: Whether to apply CLAHE

    Returns:
        Preprocessed image as numpy array (C, H, W), float32
    """
    # Ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize
    image = resize_image(image, size)

    # Convert to numpy
    img_array = np.array(image)

    # Apply CLAHE for enhanced contrast on CT scans
    if apply_contrast and HAS_CV2:
        img_array = apply_clahe(img_array)

    # Normalize for model
    return normalize_for_model(img_array)


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Convert PIL Image to base64 string for API responses (e.g., Grad-CAM)."""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def base64_to_image(b64_string: str) -> Image.Image:
    """Convert base64 string back to PIL Image."""
    data = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(data))
