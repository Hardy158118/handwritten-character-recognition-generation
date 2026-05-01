from __future__ import annotations

from config import ExperimentConfig
from datasets.emnist_dataset import get_emnist_byclass_loaders
from datasets.mnist_dataset import get_mnist_loaders
from utils.label_maps import get_num_classes, is_emnist_dataset

DATASET_CHOICES = ['clean_emnist_byclass', 'emnist_byclass', 'mnist']


def normalize_dataset_config(cfg: ExperimentConfig) -> ExperimentConfig:
    cfg.dataset_name = cfg.dataset_name.lower()
    cfg.num_classes = get_num_classes(cfg.dataset_name)
    return cfg


def make_config(dataset_name: str = 'clean_emnist_byclass', **overrides) -> ExperimentConfig:
    cfg = ExperimentConfig(dataset_name=dataset_name.lower(), num_classes=get_num_classes(dataset_name))
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    return cfg


def get_data_bundle(cfg: ExperimentConfig):
    normalize_dataset_config(cfg)
    if cfg.dataset_name == 'mnist':
        return get_mnist_loaders(cfg)
    if is_emnist_dataset(cfg.dataset_name):
        return get_emnist_byclass_loaders(cfg)
    raise ValueError(f'Unsupported dataset_name: {cfg.dataset_name}')
