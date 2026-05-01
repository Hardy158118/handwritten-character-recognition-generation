from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride) if in_channels != out_channels or stride != 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.net(x)


class ConvCVAE(nn.Module):
    """Convolutional conditional VAE for MNIST / EMNIST character generation."""

    def __init__(self, num_classes: int = 40, latent_dim: int = 96, base_channels: int = 64, image_size: int = 28):
        super().__init__()
        if image_size != 28:
            raise ValueError('ConvCVAE currently expects 28x28 grayscale images.')
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.image_size = image_size

        # Conditional image channel: class embedding is broadcast as a spatial plane.
        self.label_to_plane = nn.Embedding(num_classes, image_size * image_size)

        ch = base_channels
        self.encoder = nn.Sequential(
            ConvBlock(2, ch, stride=1),
            ConvBlock(ch, ch * 2, stride=2),       # 14x14
            ConvBlock(ch * 2, ch * 4, stride=2),   # 7x7
            ConvBlock(ch * 4, ch * 4, stride=1),
        )
        enc_dim = ch * 4 * 7 * 7
        self.fc_mu = nn.Linear(enc_dim, latent_dim)
        self.fc_logvar = nn.Linear(enc_dim, latent_dim)

        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.fc_decode = nn.Linear(latent_dim * 2, enc_dim)
        self.decoder = nn.Sequential(
            ConvBlock(ch * 4, ch * 4, stride=1),
            UpBlock(ch * 4, ch * 2),               # 14x14
            UpBlock(ch * 2, ch),                   # 28x28
            ConvBlock(ch, ch, stride=1),
            nn.Conv2d(ch, 1, kernel_size=3, padding=1),
        )

    def _condition_plane(self, y: torch.Tensor) -> torch.Tensor:
        plane = self.label_to_plane(y).view(y.shape[0], 1, self.image_size, self.image_size)
        return plane

    def encode(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cond = self._condition_plane(y)
        h = self.encoder(torch.cat([x, cond], dim=1))
        h = h.flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        label = self.label_emb(y)
        h = torch.cat([z, label], dim=1)
        h = self.fc_decode(h).view(z.shape[0], self.base_channels * 4, 7, 7)
        return torch.sigmoid(self.decoder(h))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, y)
        return recon, mu, logvar

    @torch.no_grad()
    def generate(self, labels: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        if z is None:
            z = torch.randn(labels.shape[0], self.latent_dim, device=labels.device)
        return self.decode(z, labels)
