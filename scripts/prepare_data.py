from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from datasets.emnist_dataset import CleanEMNISTByClassDataset
from utils.label_maps import describe_clean_emnist_policy, get_label_map


def download_mnist(data_root: str):
    from torchvision.datasets import MNIST

    train = MNIST(root=data_root, train=True, download=True)
    test = MNIST(root=data_root, train=False, download=True)
    return len(train), len(test)


def download_emnist_byclass(data_root: str):
    from torchvision.datasets import EMNIST

    train = EMNIST(root=data_root, split='byclass', train=True, download=True)
    test = EMNIST(root=data_root, split='byclass', train=False, download=True)
    return train, test


def print_clean_policy():
    policy = describe_clean_emnist_policy()
    print('\n[Clean EMNIST ByClass policy]')
    print(f"Kept classes   : {policy['num_kept']}")
    print(f"Removed classes: {policy['num_removed']}")
    print('Kept chars     : ' + ' '.join(policy['kept_chars']))
    print('Removed chars  : ' + ' '.join(policy['removed_chars']))


def main():
    parser = argparse.ArgumentParser(description='Download datasets and verify clean EMNIST filtering.')
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--verify-loader', action='store_true', help='Also build DataLoader once to verify transforms/splits.')
    args = parser.parse_args()

    data_root = args.data_root
    dataset = args.dataset.lower()
    print(f'[Prepare data] dataset={dataset} data_root={data_root}')

    if dataset == 'mnist':
        train_count, test_count = download_mnist(data_root)
        print('\n[MNIST]')
        print(f'Train samples: {train_count}')
        print(f'Test samples : {test_count}')
        print('Classes      : ' + ' '.join(get_label_map('mnist').chars))

    elif dataset in {'emnist_byclass', 'clean_emnist_byclass'}:
        train_raw, test_raw = download_emnist_byclass(data_root)
        print('\n[Raw EMNIST ByClass]')
        print(f'Train samples: {len(train_raw)}')
        print(f'Test samples : {len(test_raw)}')
        print(f'Raw classes  : {len(get_label_map("emnist_byclass"))}')

        if dataset == 'clean_emnist_byclass':
            clean_train = CleanEMNISTByClassDataset(train_raw, transform=None)
            clean_test = CleanEMNISTByClassDataset(test_raw, transform=None)
            print_clean_policy()
            print('\n[After filtering]')
            print(f'Clean train samples: {len(clean_train)}')
            print(f'Clean test samples : {len(clean_test)}')
            print(f'Clean classes      : {len(get_label_map("clean_emnist_byclass"))}')
            print('Note: the raw EMNIST files are not modified. Filtering and label remapping happen when the dataset is loaded.')

    else:
        raise ValueError(f'Unsupported dataset: {dataset}')

    if args.verify_loader:
        cfg = make_config(dataset)
        cfg.data_root = data_root
        bundle = get_data_bundle(cfg)
        print('\n[DataLoader verification]')
        print(f'Train loader samples: {len(bundle.train_loader.dataset)}')
        print(f'Val loader samples  : {len(bundle.val_loader.dataset)}')
        print(f'Test loader samples : {len(bundle.test_loader.dataset)}')
        print(f'Num classes         : {len(bundle.label_map)}')

    print('\nDone.')


if __name__ == '__main__':
    main()
