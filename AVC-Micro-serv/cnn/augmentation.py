"""
AVC Microservice V3.1 — Data Augmentation
==========================================
Medical-specific augmentation for CT scan images (PNG/JPEG).
Conservative transforms to preserve diagnostic information.
"""

try:
    from torchvision import transforms
    HAS_TV = True
except ImportError:
    HAS_TV = False


def get_train_transforms(image_size: int = 224):
    """Training transforms with medical-appropriate augmentation."""
    if not HAS_TV:
        return None
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_val_transforms(image_size: int = 224):
    """Validation/test transforms — deterministic, no augmentation."""
    if not HAS_TV:
        return None
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
