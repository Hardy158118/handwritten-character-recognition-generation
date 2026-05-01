from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from models.attack import pgd_attack
from models.cnn_classifier import build_classifier
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.metrics import save_summary
from utils.paths import ensure_project_dirs
from utils.seed import set_seed


def train_adv(cfg: ExperimentConfig, clean_checkpoint: str | None = None):
    if not 0.0 <= cfg.adv_clean_loss_weight <= 1.0:
        raise ValueError('adv_clean_loss_weight must be in [0, 1]')

    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    device = cfg.resolve_device()
    bundle = get_data_bundle(cfg)
    model = build_classifier(num_classes=len(bundle.label_map)).to(device)
    if clean_checkpoint is not None:
        state = load_checkpoint(clean_checkpoint, map_location=device)
        model.load_state_dict(state['model_state'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    attack_kwargs = {
        'eps': cfg.attack_eps,
        'alpha': cfg.attack_alpha,
        'steps': cfg.attack_steps,
        'clamp_min': cfg.normalized_pixel_min,
        'clamp_max': cfg.normalized_pixel_max,
    }

    for epoch in range(cfg.adv_epochs):
        model.train()
        total_loss = total_adv_loss = total_clean_loss = 0.0
        total_count = 0
        for images, labels in tqdm(bundle.train_loader, desc=f'Adv epoch {epoch + 1}', leave=False):
            images, labels = images.to(device), labels.to(device)
            adv_images = pgd_attack(model, images, labels, **attack_kwargs)
            optimizer.zero_grad(set_to_none=True)
            adv_logits = model(adv_images)
            adv_loss = F.cross_entropy(adv_logits, labels)
            clean_weight = cfg.adv_clean_loss_weight
            if clean_weight > 0.0:
                clean_logits = model(images)
                clean_loss = F.cross_entropy(clean_logits, labels)
                loss = clean_weight * clean_loss + (1.0 - clean_weight) * adv_loss
            else:
                clean_loss = adv_loss.detach().new_zeros(())
                loss = adv_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            total_adv_loss += adv_loss.item() * images.size(0)
            total_clean_loss += clean_loss.item() * images.size(0)
            total_count += images.size(0)

        denom = max(total_count, 1)
        print(
            f'adv_epoch={epoch + 1}, loss={total_loss / denom:.4f}, '
            f'adv_loss={total_adv_loss / denom:.4f}, clean_loss={total_clean_loss / denom:.4f}'
        )

    save_checkpoint({'model_state': model.state_dict(), 'cfg': cfg.asdict()}, Path(cfg.adv_checkpoint_dir) / cfg.adv_checkpoint_name)
    save_summary(
        {
            'status': 'finished',
            'dataset': cfg.dataset_name,
            'adv_epochs': cfg.adv_epochs,
            'attack_eps': cfg.attack_eps,
            'attack_alpha': cfg.attack_alpha,
            'attack_steps': cfg.attack_steps,
            'adv_clean_loss_weight': cfg.adv_clean_loss_weight,
        },
        Path(cfg.adv_output_dir) / 'adv_training_summary.json',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--clean-checkpoint', type=str, default=None)
    args = parser.parse_args()
    cfg = make_config(args.dataset)
    train_adv(cfg, clean_checkpoint=args.clean_checkpoint)
