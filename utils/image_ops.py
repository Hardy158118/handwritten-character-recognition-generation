from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps


DEFAULT_MEAN = 0.1307
DEFAULT_STD = 0.3081


def denormalize_tensor(x, mean: float = DEFAULT_MEAN, std: float = DEFAULT_STD):
    return x * std + mean


def normalize_np_image(image: np.ndarray, mean: float = DEFAULT_MEAN, std: float = DEFAULT_STD) -> np.ndarray:
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return (image - mean) / std


def to_uint8_image(image: np.ndarray) -> np.ndarray:
    x = np.clip(image, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def save_pil(image: Image.Image, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def fix_emnist_orientation_pil(img: Image.Image) -> Image.Image:
    return ImageOps.mirror(img.rotate(-90, expand=True))
