from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from inference.predict import load_classifier_model
from models.attack import fgsm_attack, pgd_attack
from utils.paths import ensure_project_dirs
from utils.plotting import save_attack_comparison
from utils.seed import set_seed


def accuracy_under_attack(model, loader, device, attack_name: str, cfg: ExperimentConfig, example_limit: int = 8):
    total_correct, total_count = 0, 0
    original_examples, adv_examples = [], []
    attack_bounds = {'clamp_min': cfg.normalized_pixel_min, 'clamp_max': cfg.normalized_pixel_max}
    for images, labels in tqdm(loader, desc=f'{attack_name} eval', leave=False):
        images, labels = images.to(device), labels.to(device)
        if attack_name == 'fgsm':
            attacked = fgsm_attack(model, images, labels, eps=cfg.attack_eps, **attack_bounds)
        elif attack_name == 'pgd':
            attacked = pgd_attack(model, images, labels, eps=cfg.attack_eps, alpha=cfg.attack_alpha, steps=cfg.attack_steps, **attack_bounds)
        else:
            attacked = images
        preds = model(attacked).argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)
        if len(original_examples) < example_limit:
            keep = min(example_limit - len(original_examples), images.size(0))
            original_examples.extend(images[:keep].detach().cpu().numpy())
            adv_examples.extend(attacked[:keep].detach().cpu().numpy())
    return total_correct / max(total_count, 1), original_examples, adv_examples


def main(cfg: ExperimentConfig, clean_checkpoint: str | None = None, adv_checkpoint: str | None = None):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    device = cfg.resolve_device()
    bundle = get_data_bundle(cfg)
    clean_checkpoint = clean_checkpoint or str(Path(cfg.classifier_checkpoint_dir) / cfg.classifier_checkpoint_name)
    adv_checkpoint = adv_checkpoint or str(Path(cfg.adv_checkpoint_dir) / cfg.adv_checkpoint_name)

    clean_model = load_classifier_model(clean_checkpoint, len(bundle.label_map), device)
    adv_model = load_classifier_model(adv_checkpoint, len(bundle.label_map), device)

    rows = []
    for model_name, model in [('clean_model', clean_model), ('adv_model', adv_model)]:
        clean_acc, _, _ = accuracy_under_attack(model, bundle.test_loader, device, 'clean', cfg)
        fgsm_acc, fgsm_orig, fgsm_adv = accuracy_under_attack(model, bundle.test_loader, device, 'fgsm', cfg)
        pgd_acc, pgd_orig, pgd_adv = accuracy_under_attack(model, bundle.test_loader, device, 'pgd', cfg)
        rows.append({'model': model_name, 'clean_accuracy': clean_acc, 'fgsm_accuracy': fgsm_acc, 'pgd_accuracy': pgd_acc})
        if model_name == 'clean_model':
            save_attack_comparison(fgsm_orig, fgsm_adv, Path(cfg.adv_output_dir) / 'fgsm_examples.png', title='FGSM Examples')
            save_attack_comparison(pgd_orig, pgd_adv, Path(cfg.adv_output_dir) / 'pgd_examples.png', title='PGD Examples')

    pd.DataFrame(rows).to_csv(Path(cfg.adv_output_dir) / 'adv_comparison.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--clean-checkpoint', type=str, default=None)
    parser.add_argument('--adv-checkpoint', type=str, default=None)
    args = parser.parse_args()
    cfg = make_config(args.dataset)
    main(cfg, clean_checkpoint=args.clean_checkpoint, adv_checkpoint=args.adv_checkpoint)
