"""Image preprocessing utilities for handwritten character recognition."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def get_train_transforms(image_size: int = 28) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def get_eval_transforms(image_size: int = 28) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def preprocess_custom_image(
    image_path: str,
    image_size: int = 28,
    invert: bool = True,
) -> torch.Tensor:
    """
    Load and preprocess a custom handwritten image for CNN inference.

    Expects dark strokes on light background (like MNIST). Set invert=True
    for light-on-dark images (typical camera/scan input).
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    if invert:
        img = 255 - img

    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(img)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = max(w, h) // 10
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(img.shape[1], x + w + pad)
        y1 = min(img.shape[0], y + h + pad)
        img = img[y0:y1, x0:x1]

    pil = Image.fromarray(img)
    transform = get_eval_transforms(image_size)
    return transform(pil).unsqueeze(0)


def normalize_sequence_image(image: np.ndarray, target_height: int = 32) -> np.ndarray:
    """Resize image height for CRNN while preserving aspect ratio."""
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_height, target_height), dtype=np.uint8)

    scale = target_height / h
    new_w = max(1, int(w * scale))
    resized = cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_AREA)
    return resized


def pad_sequence_image(
    image: np.ndarray,
    max_width: int,
    target_height: int = 32,
) -> np.ndarray:
    """Pad or crop a sequence image to fixed width for CRNN batching."""
    normalized = normalize_sequence_image(image, target_height)
    h, w = normalized.shape[:2]

    if w >= max_width:
        return normalized[:, :max_width]

    padded = np.zeros((target_height, max_width), dtype=np.uint8)
    padded[:, :w] = normalized
    return padded


def sequence_image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert grayscale sequence image to normalized tensor [1, H, W]."""
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0)
    tensor = (tensor - 0.1307) / 0.3081
    return tensor.unsqueeze(0)
