from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from config import ExperimentConfig
from datasets.transforms import get_eval_transform, get_train_transform
from utils.label_maps import get_label_map


def _load_mnist_dataset():
    from torchvision.datasets import MNIST
    return MNIST


class TransformingSubset(Dataset):
    def __init__(self, subset: Subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


@dataclass
class MNISTDataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    label_map: object


def get_mnist_loaders(cfg: ExperimentConfig) -> MNISTDataBundle:
    MNIST = _load_mnist_dataset()
    label_map = get_label_map('mnist')
    train_raw = MNIST(root=cfg.data_root, train=True, download=True)
    test_raw = MNIST(root=cfg.data_root, train=False, download=True, transform=get_eval_transform(cfg, fix_emnist=False))

    total_train = len(train_raw)
    val_size = int(total_train * cfg.val_ratio)
    train_size = total_train - val_size
    generator = torch.Generator().manual_seed(cfg.seed)
    train_subset, val_subset = random_split(train_raw, [train_size, val_size], generator=generator)

    train_dataset = TransformingSubset(train_subset, transform=get_train_transform(cfg, fix_emnist=False))
    val_dataset = TransformingSubset(val_subset, transform=get_eval_transform(cfg, fix_emnist=False))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_raw, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)
    return MNISTDataBundle(train_loader, val_loader, test_loader, label_map)
