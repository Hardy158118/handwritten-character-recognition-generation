from __future__ import annotations

from typing import Callable

from PIL import Image

from config import ExperimentConfig
from utils.image_ops import fix_emnist_orientation_pil


def _load_torchvision_transforms():
    from torchvision import transforms
    return transforms


class FixEMNISTOrientation:
    def __call__(self, img: Image.Image) -> Image.Image:
        return fix_emnist_orientation_pil(img)


class IdentityTransform:
    def __call__(self, img):
        return img


def _get_mean_std(cfg: ExperimentConfig) -> tuple[float, float]:
    return cfg.get_normalize_stats()


def get_train_transform(cfg: ExperimentConfig, fix_emnist: bool = False) -> Callable:
    transforms = _load_torchvision_transforms()
    mean, std = _get_mean_std(cfg)

    steps = []
    if fix_emnist:
        steps.append(FixEMNISTOrientation())

    if cfg.use_augmentation:
        steps.append(
            transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.95, 1.05),
                fill=0,
            )
        )

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,)),
    ])
    return transforms.Compose(steps)


def get_eval_transform(cfg: ExperimentConfig, fix_emnist: bool = False) -> Callable:
    transforms = _load_torchvision_transforms()
    mean, std = _get_mean_std(cfg)

    steps = []
    if fix_emnist:
        steps.append(FixEMNISTOrientation())

    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,)),
    ])
    return transforms.Compose(steps)
