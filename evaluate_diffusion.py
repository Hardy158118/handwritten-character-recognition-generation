from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, make_config
from inference.generate import generate_samples, load_diffusion_bundle
from inference.predict import load_classifier_model
from utils.label_maps import get_label_map
from utils.paths import ensure_project_dirs
from utils.plotting import save_image_grid
from utils.seed import set_seed


def normalized_to_classifier_input(samples: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    img01 = torch.clamp((samples + 1.0) / 2.0, 0.0, 1.0)
    return (img01 - cfg.normalize_mean) / cfg.normalize_std


@torch.no_grad()
def evaluate_method(diffusion, classifier, cfg: ExperimentConfig, labels: list[int], method: str):
    start = time.perf_counter()
    samples, samples_np = generate_samples(
        diffusion,
        labels=labels,
        method=method,
        ddim_steps=cfg.ddim_steps,
        guidance_scale=cfg.diffusion_guidance_scale,
    )
    elapsed = time.perf_counter() - start
    x = normalized_to_classifier_input(samples, cfg)
    probs = torch.softmax(classifier(x), dim=1)
    preds = probs.argmax(dim=1)
    target = torch.tensor(labels, device=probs.device)
    target_conf = probs[torch.arange(len(labels), device=probs.device), target].detach().cpu().numpy()
    pred_ids = preds.detach().cpu().numpy()
    return {
        'elapsed_seconds': elapsed,
        'avg_confidence': float(target_conf.mean()),
        'pred_ids': pred_ids,
        'target_confidences': target_conf,
        'samples_np': samples_np,
    }


def main(cfg: ExperimentConfig, n_per_method: int = 32):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    device = cfg.resolve_device()
    label_map = get_label_map(cfg.dataset_name)
    classifier_ckpt = Path(cfg.classifier_checkpoint_dir) / cfg.classifier_checkpoint_name
    diffusion_ckpt = Path(cfg.diffusion_checkpoint_dir) / cfg.diffusion_checkpoint_name
    classifier = load_classifier_model(classifier_ckpt, num_classes=len(label_map), device=device)
    _, diffusion = load_diffusion_bundle(
        diffusion_ckpt,
        num_classes=len(label_map),
        timesteps=cfg.diffusion_steps,
        device=device,
        base_channels=cfg.diffusion_base_channels,
        time_dim=cfg.diffusion_time_dim,
        beta_start=cfg.diffusion_beta_start,
        beta_end=cfg.diffusion_beta_end,
    )

    labels = [i % len(label_map) for i in range(n_per_method)]
    ddpm_res = evaluate_method(diffusion, classifier, cfg, labels, method='ddpm')
    ddim_res = evaluate_method(diffusion, classifier, cfg, labels, method='ddim')
    save_image_grid(ddim_res['samples_np'], Path(cfg.diffusion_output_dir) / 'final_generation_grid.png', ncols=8, title='DDIM Samples')

    conf_df = pd.DataFrame({
        'target_label': labels,
        'target_char': [label_map.id_to_char(i) for i in labels],
        'ddpm_confidence': ddpm_res['target_confidences'],
        'ddim_confidence': ddim_res['target_confidences'],
        'ddpm_pred': ddpm_res['pred_ids'],
        'ddim_pred': ddim_res['pred_ids'],
    })
    conf_df.to_csv(Path(cfg.diffusion_output_dir) / 'generation_confidence_report.csv', index=False)

    speed_df = pd.DataFrame([
        {'method': 'ddpm', 'steps': cfg.diffusion_steps, 'elapsed_seconds': ddpm_res['elapsed_seconds'], 'avg_confidence': ddpm_res['avg_confidence']},
        {'method': 'ddim', 'steps': cfg.ddim_steps, 'elapsed_seconds': ddim_res['elapsed_seconds'], 'avg_confidence': ddim_res['avg_confidence']},
    ])
    speed_df.to_csv(Path(cfg.diffusion_output_dir) / 'ddpm_vs_ddim.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--n', type=int, default=32)
    args = parser.parse_args()
    cfg = make_config(args.dataset)
    main(cfg, n_per_method=args.n)
