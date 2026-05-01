from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from models.numpy_mlp import NumpyMLP, NumpyMLPConfig
from utils.metrics import save_summary
from utils.paths import ensure_project_dirs
from utils.plotting import save_acc_curve, save_loss_curve
from utils.seed import set_seed


def tensor_batch_to_numpy(images, labels):
    X = images.view(images.size(0), -1).cpu().numpy().astype(np.float32)
    y = labels.cpu().numpy().astype(np.int64)
    return X, y


def compute_accuracy(model: NumpyMLP, loader) -> float:
    y_true, y_pred = [], []
    for images, labels in loader:
        X, y = tensor_batch_to_numpy(images, labels)
        preds = model.predict(X)
        y_true.extend(y.tolist())
        y_pred.extend(preds.tolist())
    if not y_true:
        return 0.0
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def train(cfg: ExperimentConfig):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    bundle = get_data_bundle(cfg)
    mlp_cfg = NumpyMLPConfig(
        input_dim=cfg.image_size * cfg.image_size,
        hidden_dim=256,
        output_dim=len(bundle.label_map),
        learning_rate=cfg.numpy_learning_rate,
        seed=cfg.seed,
    )
    model = NumpyMLP(mlp_cfg)
    epoch_losses, train_accs, val_accs = [], [], []

    for epoch in range(cfg.numpy_epochs):
        losses = []
        train_correct = 0
        train_total = 0
        for images, labels in tqdm(bundle.train_loader, desc=f'Numpy epoch {epoch + 1}', leave=False):
            X, y = tensor_batch_to_numpy(images, labels)
            cache = model.forward(X)
            loss = model.compute_loss(cache['probs'], y)
            grads = model.backward(cache, y)
            model.step(grads)
            losses.append(loss)
            preds = cache['probs'].argmax(axis=1)
            train_correct += int((preds == y).sum())
            train_total += len(y)

        avg_loss = float(np.mean(losses)) if losses else 0.0
        train_acc = float(train_correct) / max(train_total, 1)
        val_acc = compute_accuracy(model, bundle.val_loader)
        epoch_losses.append(avg_loss); train_accs.append(train_acc); val_accs.append(val_acc)
        print(f'[NumPy] Epoch {epoch + 1}/{cfg.numpy_epochs} | loss={avg_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}')

    test_acc = compute_accuracy(model, bundle.test_loader)
    save_loss_curve(epoch_losses, Path(cfg.numpy_output_dir) / 'numpy_loss_curve.png', title='NumPy MLP Loss')
    save_acc_curve(train_accs, val_accs, Path(cfg.numpy_output_dir) / 'numpy_acc_curve.png', title='NumPy MLP Accuracy')
    model.save(Path(cfg.numpy_checkpoint_dir) / 'numpy_mlp.npz')
    save_summary(
        {
            'test_accuracy': test_acc,
            'epochs': cfg.numpy_epochs,
            'learning_rate': cfg.numpy_learning_rate,
            'final_train_acc': train_accs[-1] if train_accs else None,
            'final_val_acc': val_accs[-1] if val_accs else None,
            'note': 'NumPy MLP is for principle reproduction only; Gradio uses PyTorch CNN.',
        },
        Path(cfg.numpy_output_dir) / 'numpy_summary.json',
    )
    print(f'numpy_test_accuracy={test_acc:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()
    cfg = make_config(args.dataset)
    if args.epochs is not None:
        cfg.numpy_epochs = args.epochs
    train(cfg)
