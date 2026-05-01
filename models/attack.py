from __future__ import annotations

import torch
import torch.nn.functional as F


def _resolve_clamp_bounds(clamp_min: float | None, clamp_max: float | None) -> tuple[float, float]:
    if clamp_min is None and clamp_max is None:
        return -3.0, 3.0
    if clamp_min is None or clamp_max is None:
        raise ValueError('clamp_min and clamp_max must be provided together')
    if clamp_min >= clamp_max:
        raise ValueError('clamp_min must be smaller than clamp_max')
    return float(clamp_min), float(clamp_max)


def _input_gradient(model, adv: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    adv = adv.requires_grad_(True)
    outputs = model(adv)
    loss = F.cross_entropy(outputs, labels)
    grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]
    return grad.detach()


def fgsm_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    clamp_min: float | None = None,
    clamp_max: float | None = None,
) -> torch.Tensor:
    lower, upper = _resolve_clamp_bounds(clamp_min, clamp_max)
    was_training = model.training
    model.eval()
    try:
        grad_sign = _input_gradient(model, images.detach().clone(), labels).sign()
        perturbed = images.detach() + eps * grad_sign
        return torch.clamp(perturbed, lower, upper).detach()
    finally:
        model.train(was_training)


def pgd_attack(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    alpha: float,
    steps: int,
    clamp_min: float | None = None,
    clamp_max: float | None = None,
) -> torch.Tensor:
    lower, upper = _resolve_clamp_bounds(clamp_min, clamp_max)
    original = images.detach()
    was_training = model.training
    model.eval()
    try:
        adv = original + torch.empty_like(original).uniform_(-eps, eps)
        adv = adv.clamp(lower, upper)
        for _ in range(steps):
            grad = _input_gradient(model, adv.detach(), labels).sign()
            adv = adv.detach() + alpha * grad
            delta = torch.clamp(adv - original, min=-eps, max=eps)
            adv = torch.clamp(original + delta, lower, upper)
        return adv.detach()
    finally:
        model.train(was_training)
