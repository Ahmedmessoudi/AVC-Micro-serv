"""
AVC / Stroke Prediction Microservice V3.0
==========================================
PDF Utilities — Convert PDF medical reports to images for Qwen2-VL.
Uses PyMuPDF (fitz) for fast PDF to image conversion.
"""

import os
from typing import List
from PIL import Image
from loguru import logger

try:
    import fitz
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False
    logger.warning("PyMuPDF not installed — PDF conversion disabled")


def pdf_to_images(pdf_path: str, dpi: int = 200) -> List[Image.Image]:
    """Convert PDF to list of PIL Images (one per page)."""
    if not HAS_FITZ:
        logger.error("PyMuPDF not installed")
        return []
    try:
        doc = fitz.open(pdf_path)
        images = []
        zoom = dpi / 72
        matrix = fitz.Matrix(zoom, zoom)
        for page_num in range(len(doc)):
            page = doc[page_num]
            pix = page.get_pixmap(matrix=matrix)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        doc.close()
        logger.info(f"PDF converted: {len(images)} pages")
        return images
    except Exception as e:
        logger.error(f"PDF conversion failed: {e}")
        return []


def is_pdf(file_path: str) -> bool:
    """Check if a file is a PDF."""
    return file_path.lower().endswith(".pdf")
