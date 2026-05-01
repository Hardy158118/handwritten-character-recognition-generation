from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, make_config
from inference.generate_cvae import generate_cvae_samples, load_cvae_model
from inference.predict import load_classifier_model
from utils.label_maps import get_label_map
from utils.paths import ensure_project_dirs
from utils.plotting import save_image_grid
from utils.seed import set_seed


def normalized_for_classifier(samples01: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    return (samples01 - cfg.normalize_mean) / cfg.normalize_std


@torch.no_grad()
def main(cfg: ExperimentConfig, n: int = 64):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    device = cfg.resolve_device()
    label_map = get_label_map(cfg.dataset_name)

    classifier_ckpt = Path(cfg.classifier_checkpoint_dir) / cfg.classifier_checkpoint_name
    cvae_ckpt = Path(cfg.cvae_checkpoint_dir) / cfg.cvae_checkpoint_name

    classifier = load_classifier_model(classifier_ckpt, num_classes=len(label_map), device=device)
    cvae = load_cvae_model(cvae_ckpt, num_classes=len(label_map), device=device, latent_dim=cfg.cvae_latent_dim, base_channels=cfg.cvae_base_channels)

    labels = [i % len(label_map) for i in range(n)]
    samples, samples_np = generate_cvae_samples(cvae, labels, save_path=Path(cfg.cvae_output_dir) / 'cvae_final_generation_grid.png')
    logits = classifier(normalized_for_classifier(samples, cfg))
    probs = torch.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)
    target = torch.tensor(labels, device=device)
    target_conf = probs[torch.arange(len(labels), device=device), target].detach().cpu().numpy()

    df = pd.DataFrame({
        'target_label': labels,
        'target_char': [label_map.id_to_char(i) for i in labels],
        'pred_label': preds.detach().cpu().numpy(),
        'pred_char': [label_map.id_to_char(int(i)) for i in preds.detach().cpu().numpy()],
        'target_confidence': target_conf,
    })
    df.to_csv(Path(cfg.cvae_output_dir) / 'cvae_generation_confidence_report.csv', index=False)
    save_image_grid(samples_np, Path(cfg.cvae_output_dir) / 'cvae_final_generation_grid.png', ncols=8, title='Conv-CVAE Samples')
    print(f'[CVAE Eval] avg_target_confidence={float(target_conf.mean()):.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--n', type=int, default=64)
    args = parser.parse_args()
    cfg = make_config(args.dataset)
    main(cfg, n=args.n)
