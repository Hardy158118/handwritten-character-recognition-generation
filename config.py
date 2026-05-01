from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class ExperimentConfig:
    dataset_name: str = 'clean_emnist_byclass'
    data_root: str = './data'
    image_size: int = 28
    num_classes: int = 40

    batch_size: int = 256
    numpy_batch_size: int = 256
    epochs: int = 50
    numpy_epochs: int = 10
    adv_epochs: int = 8
    diffusion_epochs: int = 120
    cvae_epochs: int = 80

    learning_rate: float = 1e-3
    numpy_learning_rate: float = 5e-2
    weight_decay: float = 1e-4
    num_workers: int = 4
    val_ratio: float = 0.1
    seed: int = 42
    topk: int = 5

    use_augmentation: bool = True

    mnist_mean: float = 0.1307
    mnist_std: float = 0.3081
    emnist_mean: float = 0.1736
    emnist_std: float = 0.3317

    optimizer_name: str = 'adamw'
    scheduler_name: str = 'plateau'
    scheduler_factor: float = 0.5
    scheduler_patience: int = 3
    scheduler_min_lr: float = 1e-6
    early_stopping_patience: int = 0

    diffusion_steps: int = 1000
    ddim_steps: int = 80
    diffusion_lr: float = 2e-4
    diffusion_weight_decay: float = 1e-4
    diffusion_beta_start: float = 1e-4
    diffusion_beta_end: float = 2e-2
    diffusion_base_channels: int = 96
    diffusion_time_dim: int = 256
    diffusion_cond_drop_prob: float = 0.1
    diffusion_guidance_scale: float = 3.0
    diffusion_ema_decay: float = 0.999
    diffusion_grad_clip: float = 1.0
    sample_every: int = 5
    sample_grid_cols: int = 8

    cvae_latent_dim: int = 96
    cvae_base_channels: int = 64
    cvae_lr: float = 2e-4
    cvae_weight_decay: float = 1e-4
    cvae_beta_max: float = 1.0
    cvae_beta_warmup_epochs: int = 20
    cvae_grad_clip: float = 1.0
    cvae_sample_every: int = 5

    attack_eps: float = 0.15
    attack_alpha: float = 0.03
    attack_steps: int = 7
    adv_clean_loss_weight: float = 0.5

    classifier_checkpoint_dir: str = './checkpoints/classifier'
    numpy_checkpoint_dir: str = './checkpoints/numpy'
    diffusion_checkpoint_dir: str = './checkpoints/diffusion'
    cvae_checkpoint_dir: str = './checkpoints/cvae'
    adv_checkpoint_dir: str = './checkpoints/adv'

    classifier_output_dir: str = './outputs/classifier'
    numpy_output_dir: str = './outputs/numpy'
    diffusion_output_dir: str = './outputs/diffusion'
    cvae_output_dir: str = './outputs/cvae'
    adv_output_dir: str = './outputs/adv'
    ui_output_dir: str = './outputs/ui_samples'

    classifier_checkpoint_name: str = 'classifier_best.pt'
    diffusion_checkpoint_name: str = 'diffusion_latest.pt'
    cvae_checkpoint_name: str = 'cvae_latest.pt'
    adv_checkpoint_name: str = 'classifier_adv.pt'

    device: str = 'auto'

    def resolve_device(self) -> str:
        import torch
        if self.device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return self.device

    def asdict(self) -> Dict[str, Any]:
        return asdict(self)

    def output_path(self, key: str) -> Path:
        return Path(getattr(self, key))

    def get_normalize_stats(self) -> tuple[float, float]:
        if self.dataset_name == 'mnist':
            return self.mnist_mean, self.mnist_std
        return self.emnist_mean, self.emnist_std

    @property
    def normalize_mean(self) -> float:
        return self.get_normalize_stats()[0]

    @property
    def normalize_std(self) -> float:
        return self.get_normalize_stats()[1]

    @property
    def normalized_pixel_min(self) -> float:
        return (0.0 - self.normalize_mean) / self.normalize_std

    @property
    def normalized_pixel_max(self) -> float:
        return (1.0 - self.normalize_mean) / self.normalize_std
