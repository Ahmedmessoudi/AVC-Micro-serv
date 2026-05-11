"""
AVC Microservice V3.1 — Grad-CAM Visualization
================================================
Visualize which brain regions the CNN focuses on for AVC detection.
Critical for medical interpretability — shows ischemic/hemorrhagic zones.
"""

import numpy as np
from PIL import Image
from loguru import logger

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class GradCAM:
    """Grad-CAM for EfficientNetB0 stroke classification."""

    def __init__(self, model, target_layer=None):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        # Default: last conv layer of EfficientNetB0 backbone
        if target_layer is None:
            target_layer = self._get_last_conv_layer()

        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _get_last_conv_layer(self):
        """Find the last convolutional layer in the backbone."""
        last_conv = None
        for module in self.model.backbone.modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv = module
        return last_conv

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap for a given input.

        Args:
            input_tensor: Preprocessed image tensor (1, 3, H, W)
            target_class: Class index (None = predicted class)

        Returns:
            Heatmap as numpy array (H, W), values 0-1
        """
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        target = output[0, target_class]
        target.backward()

        # Grad-CAM computation
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to 0-1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam

    def overlay_on_image(self, image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> Image.Image:
        """Overlay Grad-CAM heatmap on original image."""
        import matplotlib.cm as cm

        # Apply colormap (jet: blue=low, red=high attention)
        colored = cm.jet(heatmap)[:, :, :3]
        colored = (colored * 255).astype(np.uint8)
        heatmap_img = Image.fromarray(colored).resize(image.size)

        # Blend
        return Image.blend(image.convert("RGB"), heatmap_img, alpha=alpha)
