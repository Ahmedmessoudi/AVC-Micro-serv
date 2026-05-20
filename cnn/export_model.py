"""
AVC Microservice V3.1 — CNN ONNX Export
========================================
Export fine-tuned EfficientNet to ONNX for production inference.
"""

import torch
from loguru import logger
from cnn.model import load_model


def export_to_onnx(
    model_path: str,
    onnx_path: str,
    num_classes: int = 3,
    image_size: int = 260,
    backbone: str = "efficientnet_b3",
    device: str = "cpu",
):
    """Export PyTorch model to ONNX format."""
    model = load_model(
        model_path,
        num_classes=num_classes,
        backbone=backbone,
        device=device,
    )
    model.eval()

    dummy_input = torch.randn(1, 3, image_size, image_size, device=device)

    torch.onnx.export(
        model, dummy_input, onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    logger.info(f"ONNX exported: {onnx_path}")


if __name__ == "__main__":
    export_to_onnx(
        "ml/saved_models/avc_cnn_multiclass.pth",
        "ml/saved_models/avc_cnn_multiclass.onnx",
        num_classes=3,
        backbone="efficientnet_b3",
    )
