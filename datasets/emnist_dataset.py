from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from config import ExperimentConfig
from datasets.transforms import get_eval_transform, get_train_transform
from utils.label_maps import get_clean_emnist_mappings, get_label_map


def _load_emnist_dataset():
    from torchvision.datasets import EMNIST
    return EMNIST


class CleanEMNISTByClassDataset(Dataset):
    """Filter EMNIST ByClass by label and remap original ids to compact clean ids."""

    def __init__(self, base_dataset: Dataset, transform=None):
        self.base_dataset = base_dataset
        self.transform = transform
        self.original_to_clean, _ = get_clean_emnist_mappings()
        keep_original_ids = set(self.original_to_clean.keys())

        targets: Any = getattr(base_dataset, 'targets', None)
        if targets is None:
            targets = [base_dataset[i][1] for i in range(len(base_dataset))]
        if torch.is_tensor(targets):
            targets_list = targets.detach().cpu().tolist()
        else:
            targets_list = list(targets)

        self.indices = [idx for idx, y in enumerate(targets_list) if int(y) in keep_original_ids]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        base_index = self.indices[index]
        image, raw_label = self.base_dataset[base_index]
        if self.transform is not None:
            image = self.transform(image)
        clean_label = self.original_to_clean[int(raw_label)]
        return image, clean_label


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
class EMNISTDataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    label_map: object


def _build_loaders_from_raw(cfg: ExperimentConfig, train_raw: Dataset, test_dataset: Dataset, label_map) -> EMNISTDataBundle:
    total_train = len(train_raw)
    val_size = int(total_train * cfg.val_ratio)
    train_size = total_train - val_size
    generator = torch.Generator().manual_seed(cfg.seed)
    train_subset, val_subset = random_split(train_raw, [train_size, val_size], generator=generator)

    train_dataset = TransformingSubset(train_subset, transform=get_train_transform(cfg, fix_emnist=True))
    val_dataset = TransformingSubset(val_subset, transform=get_eval_transform(cfg, fix_emnist=True))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return EMNISTDataBundle(train_loader, val_loader, test_loader, label_map)


def get_emnist_byclass_loaders(cfg: ExperimentConfig) -> EMNISTDataBundle:
    EMNIST = _load_emnist_dataset()
    dataset_name = cfg.dataset_name.lower()
    if dataset_name not in {'emnist_byclass', 'clean_emnist_byclass'}:
        raise ValueError(f'Unsupported EMNIST dataset_name: {cfg.dataset_name}')

    label_map = get_label_map(dataset_name)
    train_base = EMNIST(root=cfg.data_root, split='byclass', train=True, download=True)
    test_base = EMNIST(root=cfg.data_root, split='byclass', train=False, download=True)

    if dataset_name == 'clean_emnist_byclass':
        train_raw = CleanEMNISTByClassDataset(train_base, transform=None)
        test_dataset = CleanEMNISTByClassDataset(test_base, transform=get_eval_transform(cfg, fix_emnist=True))
    else:
        train_raw = train_base
        test_dataset = EMNIST(
            root=cfg.data_root,
            split='byclass',
            train=False,
            download=True,
            transform=get_eval_transform(cfg, fix_emnist=True),
        )

    return _build_loaders_from_raw(cfg, train_raw, test_dataset, label_map)
