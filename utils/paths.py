from __future__ import annotations

from pathlib import Path
from typing import Iterable

from config import ExperimentConfig


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_project_dirs(cfg: ExperimentConfig) -> None:
    for path in [
        cfg.classifier_checkpoint_dir,
        cfg.numpy_checkpoint_dir,
        cfg.diffusion_checkpoint_dir,
        cfg.cvae_checkpoint_dir,
        cfg.adv_checkpoint_dir,
        cfg.classifier_output_dir,
        cfg.numpy_output_dir,
        cfg.diffusion_output_dir,
        cfg.cvae_output_dir,
        cfg.adv_output_dir,
        cfg.ui_output_dir,
        cfg.data_root,
    ]:
        ensure_dir(path)


def list_required_paths(paths: Iterable[str | Path]) -> list[Path]:
    return [ensure_dir(p) for p in paths]
