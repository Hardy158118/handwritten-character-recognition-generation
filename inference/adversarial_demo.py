from __future__ import annotations

import torch

from config import ExperimentConfig
from inference.predict import predict_single
from models.attack import fgsm_attack, pgd_attack


def run_attack_demo(model, image_tensor: torch.Tensor, label: int, dataset_name: str, method: str = 'fgsm', eps: float = 0.15, alpha: float = 0.03, steps: int = 7):
    cfg = ExperimentConfig(dataset_name=dataset_name)
    attack_bounds = {'clamp_min': cfg.normalized_pixel_min, 'clamp_max': cfg.normalized_pixel_max}
    label_tensor = torch.tensor([label], device=image_tensor.device, dtype=torch.long)
    x = image_tensor.unsqueeze(0) if image_tensor.ndim == 3 else image_tensor
    if method == 'pgd':
        adv = pgd_attack(model, x, label_tensor, eps=eps, alpha=alpha, steps=steps, **attack_bounds)
    else:
        adv = fgsm_attack(model, x, label_tensor, eps=eps, **attack_bounds)
    original_pred = predict_single(model, x, dataset_name)
    adv_pred = predict_single(model, adv, dataset_name)
    return {'original': x.detach().cpu(), 'adversarial': adv.detach().cpu(), 'original_pred': original_pred, 'adv_pred': adv_pred}
