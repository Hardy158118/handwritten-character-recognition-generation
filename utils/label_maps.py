from __future__ import annotations

from typing import Dict, List

EMNIST_BYCLASS_CHARS = list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
MNIST_CHARS = list('0123456789')

# Strict-cleaned EMNIST ByClass label set.
# Rule: for visually similar groups keep only one stable representative.
# 0/O/o -> 0; 1/I/i/l -> 1; 2/Z/z -> 2; 5/S/s -> s;
# 6/G -> 6; 9/g/q -> 9; similar uppercase/lowercase pairs keep lowercase.
CLEAN_EMNIST_BYCLASS_CHARS = list(
    '012346789'
    'ABDEFHJLQRT'
    'abcdefhjkmnprstuvwxy'
)

CLEAN_EMNIST_REMOVED_CHARS = [
    'O', 'o',
    'I', 'i', 'l',
    'Z', 'z',
    '5', 'S',
    'G',
    'g', 'q',
    'C',
    'K',
    'M',
    'N',
    'P',
    'U',
    'V',
    'W',
    'X',
    'Y',
]


class LabelMap:
    def __init__(self, chars: List[str]):
        self.chars = list(chars)
        self.id_to_char_map: Dict[int, str] = {idx: ch for idx, ch in enumerate(self.chars)}
        self.char_to_id_map: Dict[str, int] = {ch: idx for idx, ch in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    def id_to_char(self, idx: int) -> str:
        return self.id_to_char_map[int(idx)]

    def char_to_id(self, ch: str) -> int:
        return self.char_to_id_map[ch]

    def display_choices(self) -> list[str]:
        return [f'{idx}: {self.id_to_char(idx)}' for idx in range(len(self.chars))]


def get_label_map(dataset_name: str) -> LabelMap:
    dataset_name = dataset_name.lower()
    if dataset_name == 'mnist':
        return LabelMap(MNIST_CHARS)
    if dataset_name == 'emnist_byclass':
        return LabelMap(EMNIST_BYCLASS_CHARS)
    if dataset_name == 'clean_emnist_byclass':
        return LabelMap(CLEAN_EMNIST_BYCLASS_CHARS)
    raise ValueError(f'Unsupported dataset_name: {dataset_name}')


def get_num_classes(dataset_name: str) -> int:
    return len(get_label_map(dataset_name))


def is_emnist_dataset(dataset_name: str) -> bool:
    return dataset_name.lower() in {'emnist_byclass', 'clean_emnist_byclass'}


def get_clean_emnist_mappings() -> tuple[dict[int, int], dict[int, int]]:
    """Return original->clean and clean->original integer label mappings."""
    raw_char_to_id = {ch: idx for idx, ch in enumerate(EMNIST_BYCLASS_CHARS)}
    original_to_clean: dict[int, int] = {}
    clean_to_original: dict[int, int] = {}
    for clean_idx, ch in enumerate(CLEAN_EMNIST_BYCLASS_CHARS):
        original_idx = raw_char_to_id[ch]
        original_to_clean[original_idx] = clean_idx
        clean_to_original[clean_idx] = original_idx
    return original_to_clean, clean_to_original


def describe_clean_emnist_policy() -> dict:
    return {
        'kept_chars': CLEAN_EMNIST_BYCLASS_CHARS,
        'removed_chars': CLEAN_EMNIST_REMOVED_CHARS,
        'num_kept': len(CLEAN_EMNIST_BYCLASS_CHARS),
        'num_removed': len(CLEAN_EMNIST_REMOVED_CHARS),
        'groups': {
            '0/O/o': {'keep': '0', 'remove': ['O', 'o']},
            '1/I/i/l': {'keep': '1', 'remove': ['I', 'i', 'l']},
            '2/Z/z': {'keep': '2', 'remove': ['Z', 'z']},
            '5/S/s': {'keep': 's', 'remove': ['5', 'S']},
            '6/G': {'keep': '6', 'remove': ['G']},
            '9/g/q': {'keep': '9', 'remove': ['g', 'q']},
            'C/c': {'keep': 'c', 'remove': ['C']},
            'K/k': {'keep': 'k', 'remove': ['K']},
            'M/m': {'keep': 'm', 'remove': ['M']},
            'N/n': {'keep': 'n', 'remove': ['N']},
            'P/p': {'keep': 'p', 'remove': ['P']},
            'U/u': {'keep': 'u', 'remove': ['U']},
            'V/v': {'keep': 'v', 'remove': ['V']},
            'W/w': {'keep': 'w', 'remove': ['W']},
            'X/x': {'keep': 'x', 'remove': ['X']},
            'Y/y': {'keep': 'y', 'remove': ['Y']},
        },
    }
