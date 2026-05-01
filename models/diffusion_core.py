from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class DiffusionSchedule:
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    sqrt_recip_alphas: torch.Tensor
    posterior_variance: torch.Tensor


class GaussianDiffusion:
    def __init__(self, model, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 2e-2, device: str = 'cpu'):
        self.model = model
        self.timesteps = timesteps
        self.device = device
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.schedule = self._build_schedule(timesteps, beta_start, beta_end, device)

    @staticmethod
    def _build_schedule(timesteps: int, beta_start: float, beta_end: float, device: str) -> DiffusionSchedule:
        # Cosine-like schedules are good, but linear remains stable and compatible with old checkpoints.
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, device=device), alphas_cumprod[:-1]], dim=0)
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        return DiffusionSchedule(
            betas=betas,
            alphas=alphas,
            alphas_cumprod=alphas_cumprod,
            alphas_cumprod_prev=alphas_cumprod_prev,
            sqrt_alphas_cumprod=sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod,
            sqrt_recip_alphas=sqrt_recip_alphas,
            posterior_variance=posterior_variance,
        )

    def _extract(self, values: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
        out = values.gather(-1, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = self._extract(self.schedule.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.schedule.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def model_predict(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, guidance_scale: float = 1.0) -> torch.Tensor:
        if guidance_scale == 1.0:
            return self.model(x, t, y, cond_drop_prob=0.0)
        eps_cond = self.model(x, t, y, cond_drop_prob=0.0)
        eps_uncond = self.model(x, t, None, cond_drop_prob=0.0)
        return eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    def p_losses(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        noise: torch.Tensor | None = None,
        cond_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        noise_pred = self.model(x_noisy, t, y, cond_drop_prob=cond_drop_prob)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, guidance_scale: float = 1.0) -> torch.Tensor:
        betas_t = self._extract(self.schedule.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.schedule.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = self._extract(self.schedule.sqrt_recip_alphas, t, x.shape)
        eps = self.model_predict(x, t, y, guidance_scale=guidance_scale)
        model_mean = sqrt_recip_alphas_t * (x - betas_t * eps / sqrt_one_minus_alphas_cumprod_t)
        posterior_variance_t = self._extract(self.schedule.posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * torch.sqrt(torch.clamp(posterior_variance_t, min=1e-20)) * noise

    @torch.no_grad()
    def sample_ddpm(self, shape, y: torch.Tensor, guidance_scale: float = 1.0) -> torch.Tensor:
        x = torch.randn(shape, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            x = self.p_sample(x, t, y, guidance_scale=guidance_scale)
        return torch.clamp(x, -1.0, 1.0)

    @torch.no_grad()
    def sample_ddim(
        self,
        shape,
        y: torch.Tensor,
        ddim_steps: int = 80,
        eta: float = 0.0,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        x = torch.randn(shape, device=self.device)
        step_indices = torch.linspace(self.timesteps - 1, 0, ddim_steps, device=self.device).long()
        for idx, i in enumerate(step_indices):
            t = torch.full((shape[0],), int(i.item()), device=self.device, dtype=torch.long)
            alpha_t = self._extract(self.schedule.alphas_cumprod, t, x.shape)
            noise_pred = self.model_predict(x, t, y, guidance_scale=guidance_scale)
            pred_x0 = (x - torch.sqrt(torch.clamp(1 - alpha_t, min=1e-8)) * noise_pred) / torch.sqrt(torch.clamp(alpha_t, min=1e-8))
            pred_x0 = torch.clamp(pred_x0, -1.5, 1.5)
            if idx == len(step_indices) - 1:
                x = pred_x0
                continue
            next_t = torch.full((shape[0],), int(step_indices[idx + 1].item()), device=self.device, dtype=torch.long)
            alpha_next = self._extract(self.schedule.alphas_cumprod, next_t, x.shape)
            sigma = eta * torch.sqrt((1 - alpha_next) / torch.clamp(1 - alpha_t, min=1e-8)) * torch.sqrt(torch.clamp(1 - alpha_t / alpha_next, min=0.0))
            noise = torch.randn_like(x)
            x = torch.sqrt(alpha_next) * pred_x0 + torch.sqrt(torch.clamp(1 - alpha_next - sigma ** 2, min=0.0)) * noise_pred + sigma * noise
        return torch.clamp(x, -1.0, 1.0)
