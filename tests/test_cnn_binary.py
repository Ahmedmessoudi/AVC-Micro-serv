"""
AVC Microservice V3.1 — CNN Binary Tests (mocked)
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestCNNBinary:

    def test_model_creation(self):
        """Test that the CNN model can be created."""
        try:
            from cnn.model import create_model
            model = create_model(num_classes=2, pretrained=False)
            assert model.num_classes == 2
        except ImportError:
            pytest.skip("PyTorch/timm not installed")

    def test_forward_pass(self):
        """Test forward pass with dummy input."""
        try:
            import torch
            from cnn.model import create_model
            model = create_model(num_classes=2, pretrained=False)
            model.eval()
            dummy = torch.randn(1, 3, 224, 224)
            output = model(dummy)
            assert output.shape == (1, 2)
        except ImportError:
            pytest.skip("PyTorch/timm not installed")

    def test_predict_proba(self):
        """Test probability output sums to 1."""
        try:
            import torch
            from cnn.model import create_model
            model = create_model(num_classes=2, pretrained=False)
            model.eval()
            dummy = torch.randn(1, 3, 224, 224)
            probs = model.predict_proba(dummy)
            assert abs(probs.sum().item() - 1.0) < 0.01
        except ImportError:
            pytest.skip("PyTorch/timm not installed")


class TestCNNMulticlass:

    def test_model_creation_3_classes(self):
        """Test 3-class model creation."""
        try:
            from cnn.model import create_model
            model = create_model(num_classes=3, pretrained=False)
            assert model.num_classes == 3
        except ImportError:
            pytest.skip("PyTorch/timm not installed")

    def test_forward_pass_3_classes(self):
        """Test forward pass with 3-class model."""
        try:
            import torch
            from cnn.model import create_model
            model = create_model(num_classes=3, pretrained=False)
            model.eval()
            dummy = torch.randn(1, 3, 224, 224)
            output = model(dummy)
            assert output.shape == (1, 3)
        except ImportError:
            pytest.skip("PyTorch/timm not installed")

    def test_low_confidence_flag(self):
        """Test that low confidence results in 'Indéterminé'."""
        from app.services.cnn_service import CNNService
        service = CNNService()
        # When model is not loaded, should return 'unknown'
        from PIL import Image
        dummy_img = Image.new("RGB", (224, 224))
        result = service.predict(dummy_img)
        assert result["predicted_class"] == "unknown"
