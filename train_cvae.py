from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from models.cvae import ConvCVAE
from utils.checkpoint import save_checkpoint
from utils.paths import ensure_project_dirs
from utils.plotting import save_image_grid, save_loss_curve
from utils.seed import set_seed


def to_image01(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    return torch.clamp(x * std + mean, 0.0, 1.0)


def cvae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float):
    recon_loss = F.binary_cross_entropy(recon, x, reduction='mean')
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss.detach(), kl.detach()


@torch.no_grad()
def save_samples(model: ConvCVAE, labels: torch.Tensor, path: Path):
    model.eval()
    samples = model.generate(labels)
    save_image_grid(samples.detach().cpu().numpy(), path, ncols=8, title='Conv-CVAE Samples')


def train(cfg: ExperimentConfig):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    device = cfg.resolve_device()

    # Generative models should learn the clean data distribution, not classifier augmentation noise.
    cfg.use_augmentation = False
    mean, std = cfg.get_normalize_stats()

    bundle = get_data_bundle(cfg)
    model = ConvCVAE(
        num_classes=len(bundle.label_map),
        latent_dim=cfg.cvae_latent_dim,
        base_channels=cfg.cvae_base_channels,
        image_size=cfg.image_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.cvae_lr, weight_decay=cfg.cvae_weight_decay)

    epoch_losses = []
    epoch_recon = []
    epoch_kl = []
    fixed_labels = torch.arange(min(len(bundle.label_map), 32), device=device, dtype=torch.long)

    latest_path = Path(cfg.cvae_checkpoint_dir) / cfg.cvae_checkpoint_name
    best_path = Path(cfg.cvae_checkpoint_dir) / 'cvae_best.pt'
    best_loss = float('inf')

    print(f'[CVAE] device={device} dataset={cfg.dataset_name} classes={len(bundle.label_map)}')

    for epoch in range(cfg.cvae_epochs):
        model.train()
        losses, recons, kls = [], [], []
        beta = cfg.cvae_beta_max * min(1.0, float(epoch + 1) / max(1, cfg.cvae_beta_warmup_epochs))

        for images, labels in tqdm(bundle.train_loader, desc=f'CVAE epoch {epoch + 1}', leave=False):
            images = to_image01(images.to(device), mean, std)
            labels = labels.to(device)
            recon, mu, logvar = model(images, labels)
            loss, recon_loss, kl = cvae_loss(recon, images, mu, logvar, beta=beta)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.cvae_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.cvae_grad_clip)
            optimizer.step()

            losses.append(float(loss.item()))
            recons.append(float(recon_loss.item()))
            kls.append(float(kl.item()))

        mean_loss = sum(losses) / max(len(losses), 1)
        mean_recon = sum(recons) / max(len(recons), 1)
        mean_kl = sum(kls) / max(len(kls), 1)
        epoch_losses.append(mean_loss)
        epoch_recon.append(mean_recon)
        epoch_kl.append(mean_kl)

        payload = {'model_state': model.state_dict(), 'epoch': epoch + 1, 'cfg': cfg.asdict(), 'loss': mean_loss}
        save_checkpoint(payload, latest_path)
        if mean_loss < best_loss:
            best_loss = mean_loss
            save_checkpoint(payload, best_path)

        if (epoch + 1) % cfg.cvae_sample_every == 0:
            save_samples(model, fixed_labels, Path(cfg.cvae_output_dir) / f'cvae_samples_epoch_{epoch + 1:03d}.png')

        print(
            f'[CVAE] epoch={epoch + 1}/{cfg.cvae_epochs} '
            f'loss={mean_loss:.4f} recon={mean_recon:.4f} kl={mean_kl:.4f} beta={beta:.3f}'
        )

    save_loss_curve(epoch_losses, Path(cfg.cvae_output_dir) / 'cvae_loss_curve.png', title='CVAE Total Loss')
    save_loss_curve(epoch_recon, Path(cfg.cvae_output_dir) / 'cvae_recon_loss_curve.png', title='CVAE Reconstruction Loss')
    save_loss_curve(epoch_kl, Path(cfg.cvae_output_dir) / 'cvae_kl_curve.png', title='CVAE KL')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--latent-dim', type=int, default=None)
    parser.add_argument('--base-channels', type=int, default=None)
    args = parser.parse_args()

    cfg = make_config(args.dataset)
    if args.epochs is not None:
        cfg.cvae_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.cvae_lr = args.lr
    if args.latent_dim is not None:
        cfg.cvae_latent_dim = args.latent_dim
    if args.base_channels is not None:
        cfg.cvae_base_channels = args.base_channels
    train(cfg)
