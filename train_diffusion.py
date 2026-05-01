from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from models.diffusion_core import GaussianDiffusion
from models.unet_diffusion import ConditionalUNet
from utils.checkpoint import save_checkpoint
from utils.paths import ensure_project_dirs
from utils.plotting import save_image_grid, save_loss_curve
from utils.seed import set_seed


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.ema_model = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        msd = model.state_dict()
        for key, value in self.ema_model.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(msd[key].detach(), alpha=1.0 - self.decay)
            else:
                value.copy_(msd[key])


def to_diffusion_range(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    x01 = torch.clamp(x * std + mean, 0.0, 1.0)
    return x01 * 2.0 - 1.0


@torch.no_grad()
def save_diffusion_samples(diffusion: GaussianDiffusion, labels: torch.Tensor, cfg: ExperimentConfig, path: Path):
    diffusion.model.eval()
    samples = diffusion.sample_ddim(
        shape=(len(labels), 1, cfg.image_size, cfg.image_size),
        y=labels,
        ddim_steps=cfg.ddim_steps,
        guidance_scale=cfg.diffusion_guidance_scale,
    )
    samples_np = ((samples.detach().cpu().numpy() + 1.0) / 2.0).clip(0.0, 1.0)
    save_image_grid(samples_np, path, ncols=cfg.sample_grid_cols, title='EMA DDIM Samples')


def train(cfg: ExperimentConfig):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    device = cfg.resolve_device()

    # Diffusion learns the data distribution directly; do not use classifier augmentation.
    cfg.use_augmentation = False
    mean, std = cfg.get_normalize_stats()

    bundle = get_data_bundle(cfg)
    model = ConditionalUNet(
        num_classes=len(bundle.label_map),
        base_channels=cfg.diffusion_base_channels,
        time_dim=cfg.diffusion_time_dim,
    ).to(device)
    ema = EMA(model, decay=cfg.diffusion_ema_decay)

    diffusion = GaussianDiffusion(
        model=model,
        timesteps=cfg.diffusion_steps,
        beta_start=cfg.diffusion_beta_start,
        beta_end=cfg.diffusion_beta_end,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.diffusion_lr, weight_decay=cfg.diffusion_weight_decay)
    epoch_losses = []

    fixed_labels = torch.arange(min(len(bundle.label_map), 32), device=device, dtype=torch.long)
    latest_path = Path(cfg.diffusion_checkpoint_dir) / cfg.diffusion_checkpoint_name
    best_path = Path(cfg.diffusion_checkpoint_dir) / 'diffusion_best.pt'
    best_loss = float('inf')

    print(
        f'[Diffusion] device={device} dataset={cfg.dataset_name} classes={len(bundle.label_map)} '
        f'steps={cfg.diffusion_steps} base_channels={cfg.diffusion_base_channels} cfg_scale={cfg.diffusion_guidance_scale}'
    )

    for epoch in range(cfg.diffusion_epochs):
        model.train()
        losses = []

        for images, labels in tqdm(bundle.train_loader, desc=f'Diffusion epoch {epoch + 1}', leave=False):
            images = to_diffusion_range(images.to(device), mean, std)
            labels = labels.to(device)
            t = torch.randint(0, cfg.diffusion_steps, (images.size(0),), device=device).long()

            loss = diffusion.p_losses(images, t, labels, cond_drop_prob=cfg.diffusion_cond_drop_prob)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.diffusion_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.diffusion_grad_clip)
            optimizer.step()
            ema.update(model)
            losses.append(float(loss.item()))

        mean_loss = float(sum(losses) / max(len(losses), 1))
        epoch_losses.append(mean_loss)

        payload = {
            'model_state': model.state_dict(),
            'ema_model_state': ema.ema_model.state_dict(),
            'epoch': epoch + 1,
            'cfg': cfg.asdict(),
            'loss': mean_loss,
        }
        save_checkpoint(payload, latest_path)
        if mean_loss < best_loss:
            best_loss = mean_loss
            save_checkpoint(payload, best_path)

        if (epoch + 1) % cfg.sample_every == 0:
            ema_diffusion = GaussianDiffusion(
                model=ema.ema_model,
                timesteps=cfg.diffusion_steps,
                beta_start=cfg.diffusion_beta_start,
                beta_end=cfg.diffusion_beta_end,
                device=device,
            )
            save_diffusion_samples(
                ema_diffusion,
                fixed_labels,
                cfg,
                Path(cfg.diffusion_output_dir) / f'samples_epoch_{epoch + 1:03d}.png',
            )

        print(f'[Diffusion] epoch={epoch + 1}/{cfg.diffusion_epochs} loss={mean_loss:.4f}')

    save_loss_curve(epoch_losses, Path(cfg.diffusion_output_dir) / 'diffusion_loss_curve.png', title='Diffusion Loss')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--base-channels', type=int, default=None)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--ddim-steps', type=int, default=None)
    parser.add_argument('--guidance-scale', type=float, default=None)
    args = parser.parse_args()

    cfg = make_config(args.dataset)
    if args.epochs is not None:
        cfg.diffusion_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.diffusion_lr = args.lr
    if args.base_channels is not None:
        cfg.diffusion_base_channels = args.base_channels
    if args.steps is not None:
        cfg.diffusion_steps = args.steps
    if args.ddim_steps is not None:
        cfg.ddim_steps = args.ddim_steps
    if args.guidance_scale is not None:
        cfg.diffusion_guidance_scale = args.guidance_scale
    train(cfg)
