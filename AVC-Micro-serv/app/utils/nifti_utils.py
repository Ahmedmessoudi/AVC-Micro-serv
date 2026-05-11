"""
AVC / Stroke Prediction Microservice V3.0
==========================================
NIfTI Utilities — Reading NIfTI medical images (IRM/CT volumes).

Handles:
- NIfTI file reading using nibabel
- Volume slicing (axial, sagittal, coronal)
- DWI / FLAIR / ADC modality extraction
- 3D volume to 2D slice conversion
"""

import numpy as np
from PIL import Image
from loguru import logger
from typing import Optional, List

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False
    logger.warning("nibabel not installed — NIfTI reading disabled")


def read_nifti(path: str) -> Optional[np.ndarray]:
    """
    Read a NIfTI file and return the 3D volume.

    Args:
        path: Path to .nii or .nii.gz file

    Returns:
        3D numpy array (X, Y, Z), or None if reading fails
    """
    if not HAS_NIBABEL:
        logger.error("nibabel not installed — cannot read NIfTI files")
        return None

    try:
        nii = nib.load(path)
        data = nii.get_fdata().astype(np.float32)
        logger.debug(f"NIfTI read: {path} | shape={data.shape}")
        return data
    except Exception as e:
        logger.error(f"Failed to read NIfTI: {path} — {e}")
        return None


def get_middle_slice(volume: np.ndarray, axis: int = 2) -> np.ndarray:
    """
    Extract the middle axial slice from a 3D volume.

    Args:
        volume: 3D numpy array
        axis: Slicing axis (0=sagittal, 1=coronal, 2=axial)

    Returns:
        2D numpy array (the middle slice)
    """
    mid_idx = volume.shape[axis] // 2
    return np.take(volume, mid_idx, axis=axis)


def volume_to_slices(
    volume: np.ndarray,
    axis: int = 2,
    num_slices: int = 5,
) -> List[np.ndarray]:
    """
    Extract evenly spaced slices from a 3D volume.

    Useful for getting representative slices for CNN classification
    without processing the entire volume.

    Args:
        volume: 3D numpy array
        axis: Slicing axis
        num_slices: Number of slices to extract

    Returns:
        List of 2D numpy arrays
    """
    total = volume.shape[axis]
    # Skip first/last 10% (usually empty/noisy)
    start = int(total * 0.1)
    end = int(total * 0.9)
    indices = np.linspace(start, end, num_slices, dtype=int)

    slices = []
    for idx in indices:
        s = np.take(volume, idx, axis=axis)
        slices.append(s)

    return slices


def normalize_slice(slice_2d: np.ndarray) -> np.ndarray:
    """
    Normalize a 2D slice to 0-255 range.

    Args:
        slice_2d: 2D numpy array

    Returns:
        Normalized uint8 array
    """
    s_min = slice_2d.min()
    s_max = slice_2d.max()
    if s_max - s_min == 0:
        return np.zeros_like(slice_2d, dtype=np.uint8)
    normalized = ((slice_2d - s_min) / (s_max - s_min) * 255).astype(np.uint8)
    return normalized


def nifti_to_pil(path: str, slice_index: Optional[int] = None) -> Optional[Image.Image]:
    """
    Convert a NIfTI file to a PIL Image (single slice).

    Args:
        path: Path to .nii or .nii.gz file
        slice_index: Specific axial slice index (None = middle slice)

    Returns:
        PIL Image in RGB mode, or None if conversion fails
    """
    volume = read_nifti(path)
    if volume is None:
        return None

    if slice_index is not None:
        slice_2d = np.take(volume, min(slice_index, volume.shape[2] - 1), axis=2)
    else:
        slice_2d = get_middle_slice(volume)

    normalized = normalize_slice(slice_2d)
    img = Image.fromarray(normalized, mode="L").convert("RGB")
    logger.debug(f"NIfTI → PIL: {img.size}")
    return img
