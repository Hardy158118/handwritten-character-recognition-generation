from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def _valid_groups(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, emb_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(_valid_groups(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_valid_groups(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_channels)
        self.act = nn.SiLU()
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.emb_proj(self.act(emb))[:, :, None, None]
        h = self.conv2(self.dropout(self.act(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_valid_groups(channels), channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        out = self.proj(out).transpose(1, 2).reshape(b, c, h, w)
        return x + out


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class ConditionalUNet(nn.Module):
    """Stronger conditional UNet for 28x28 character diffusion.

    Supports classifier-free guidance by reserving one extra null label embedding.
    """

    def __init__(
        self,
        num_classes: int = 40,
        base_channels: int = 96,
        time_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.null_label = num_classes
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.class_emb = nn.Embedding(num_classes + 1, time_dim)

        ch = base_channels
        self.in_conv = nn.Conv2d(1, ch, kernel_size=3, padding=1)

        self.down1a = ResidualBlock(ch, ch, time_dim, dropout)
        self.down1b = ResidualBlock(ch, ch, time_dim, dropout)
        self.downsample1 = Downsample(ch)

        self.down2a = ResidualBlock(ch, ch * 2, time_dim, dropout)
        self.attn2 = SelfAttention2d(ch * 2)
        self.down2b = ResidualBlock(ch * 2, ch * 2, time_dim, dropout)
        self.downsample2 = Downsample(ch * 2)

        self.down3a = ResidualBlock(ch * 2, ch * 4, time_dim, dropout)
        self.attn3 = SelfAttention2d(ch * 4)
        self.down3b = ResidualBlock(ch * 4, ch * 4, time_dim, dropout)

        self.mid1 = ResidualBlock(ch * 4, ch * 4, time_dim, dropout)
        self.mid_attn = SelfAttention2d(ch * 4)
        self.mid2 = ResidualBlock(ch * 4, ch * 4, time_dim, dropout)

        self.up2 = Upsample(ch * 4)
        self.up2a = ResidualBlock(ch * 4 + ch * 2, ch * 2, time_dim, dropout)
        self.up2_attn = SelfAttention2d(ch * 2)
        self.up2b = ResidualBlock(ch * 2, ch * 2, time_dim, dropout)

        self.up1 = Upsample(ch * 2)
        self.up1a = ResidualBlock(ch * 2 + ch, ch, time_dim, dropout)
        self.up1b = ResidualBlock(ch, ch, time_dim, dropout)

        self.out_norm = nn.GroupNorm(_valid_groups(ch), ch)
        self.out = nn.Conv2d(ch, 1, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def _condition_embedding(self, t: torch.Tensor, y: torch.Tensor, cond_drop_prob: float) -> torch.Tensor:
        if y is None:
            y = torch.full((t.shape[0],), self.null_label, device=t.device, dtype=torch.long)
        else:
            y = y.clone().long()
            if self.training and cond_drop_prob > 0.0:
                drop_mask = torch.rand(y.shape[0], device=y.device) < cond_drop_prob
                y[drop_mask] = self.null_label
        return self.time_mlp(t) + self.class_emb(y)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None, cond_drop_prob: float = 0.0) -> torch.Tensor:
        emb = self._condition_embedding(t, y, cond_drop_prob)

        x = self.in_conv(x_t)
        d1 = self.down1b(self.down1a(x, emb), emb)
        x = self.downsample1(d1)

        x = self.down2a(x, emb)
        x = self.attn2(x)
        d2 = self.down2b(x, emb)
        x = self.downsample2(d2)

        x = self.down3a(x, emb)
        x = self.attn3(x)
        x = self.down3b(x, emb)

        x = self.mid2(self.mid_attn(self.mid1(x, emb)), emb)

        x = self.up2(x)
        x = torch.cat([x, d2], dim=1)
        x = self.up2b(self.up2_attn(self.up2a(x, emb)), emb)

        x = self.up1(x)
        x = torch.cat([x, d1], dim=1)
        x = self.up1b(self.up1a(x, emb), emb)

        return self.out(self.act(self.out_norm(x)))


# Backward-compatible name used by old scripts/checkpoints.
SmallConditionalUNet = ConditionalUNet
