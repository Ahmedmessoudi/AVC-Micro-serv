"""
AVC Microservice V3.1 — Data Augmentation
==========================================
Medical-specific augmentation for CT scan images (PNG/JPEG).
GPU training config with stronger regularization.
"""

try:
    from torchvision import transforms
    HAS_TV = True
except ImportError:
    HAS_TV = False


def get_train_transforms(image_size: int = 260):
    """Training transforms with stronger regularization (Colab config)."""
    if not HAS_TV:
        return None
    return transforms.Compose([
        transforms.Resize((image_size + 24, image_size + 24)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.15),
        transforms.RandomRotation(degrees=25),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=5),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])


def get_val_transforms(image_size: int = 260):
    """Validation/test transforms — deterministic, no augmentation."""
    if not HAS_TV:
        return None
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
