from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def save_loss_curve(losses: Sequence[float], path: str | Path, title: str = 'Loss Curve') -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(losses, label='loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def save_acc_curve(
    train_acc: Sequence[float],
    val_acc: Sequence[float],
    path: str | Path,
    title: str = 'Accuracy Curve'
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(train_acc, label='train_acc')
    plt.plot(val_acc, label='val_acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def save_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    path: str | Path,
    max_classes: int | None = None
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    if max_classes is not None and len(labels) > max_classes:
        labels = labels[:max_classes]
        cm = cm[:max_classes, :max_classes]

    labels = [str(x) for x in labels]
    n = len(labels)
    fig_size = max(12, min(22, n * 0.35))

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=labels,
        yticklabels=labels,
        ylabel='True label',
        xlabel='Predicted label',
        title='Confusion Matrix'
    )

    plt.setp(ax.get_xticklabels(), rotation=90, ha='center', fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], 'd'),
                ha='center',
                va='center',
                color='white' if cm[i, j] > thresh else 'black',
                fontsize=4,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_image_grid(images: np.ndarray, path: str | Path, ncols: int = 8, title: str | None = None) -> None:
    images = np.asarray(images)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    if images.ndim == 4:
        images = images[:, 0]

    n = len(images)
    ncols = min(ncols, max(1, n))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.5))
    axes = np.atleast_2d(axes)

    for ax in axes.flat:
        ax.axis('off')

    for idx, img in enumerate(images):
        ax = axes.flat[idx]
        ax.imshow(img, cmap='gray')
        ax.axis('off')

    if title:
        fig.suptitle(title)

    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def save_attack_comparison(
    originals: np.ndarray,
    adversarials: np.ndarray,
    path: str | Path,
    title: str = 'Attack Comparison'
) -> None:
    originals = np.asarray(originals)
    adversarials = np.asarray(adversarials)

    if originals.ndim == 4:
        originals = originals[:, 0]
    if adversarials.ndim == 4:
        adversarials = adversarials[:, 0]

    n = min(len(originals), len(adversarials), 8)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4))

    for i in range(n):
        axes[0, i].imshow(originals[i], cmap='gray')
        axes[0, i].axis('off')
        axes[1, i].imshow(adversarials[i], cmap='gray')
        axes[1, i].axis('off')

    fig.suptitle(title)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close(fig)
