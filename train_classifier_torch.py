from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from evaluate_classifier import evaluate
from models.cnn_classifier import build_classifier
from utils.checkpoint import save_checkpoint
from utils.logger import get_logger
from utils.paths import ensure_project_dirs
from utils.plotting import save_acc_curve, save_loss_curve
from utils.seed import set_seed


def build_optimizer(cfg: ExperimentConfig, model: torch.nn.Module):
    if cfg.optimizer_name.lower() == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def build_scheduler(cfg: ExperimentConfig, optimizer: torch.optim.Optimizer):
    if cfg.scheduler_name.lower() == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=cfg.scheduler_factor,
            patience=cfg.scheduler_patience,
            min_lr=cfg.scheduler_min_lr,
        )
    return None


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, total_correct, total_count = 0.0, 0, 0

    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_count += images.size(0)

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def train(cfg: ExperimentConfig):
    ensure_project_dirs(cfg)
    set_seed(cfg.seed)
    logger = get_logger('train_classifier', str(Path(cfg.classifier_output_dir) / 'train.log'))
    device = cfg.resolve_device()

    bundle = get_data_bundle(cfg)
    num_classes = len(bundle.label_map)
    model = build_classifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    train_losses, train_accs, val_losses, val_accs = [], [], [], []
    best_val_acc = -1.0
    patience_counter = 0
    best_path = Path(cfg.classifier_checkpoint_dir) / cfg.classifier_checkpoint_name
    latest_path = Path(cfg.classifier_checkpoint_dir) / 'classifier_latest.pt'

    logger.info(
        f'Start training | device={device} dataset={cfg.dataset_name} num_classes={num_classes} '
        f'optimizer={cfg.optimizer_name} scheduler={cfg.scheduler_name} lr={cfg.learning_rate}'
    )

    for epoch in range(cfg.epochs):
        train_loss, train_acc = run_epoch(model, bundle.train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, bundle.val_loader, criterion, optimizer, device, train=False)

        train_losses.append(train_loss); train_accs.append(train_acc)
        val_losses.append(val_loss); val_accs.append(val_acc)
        if scheduler is not None:
            scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']

        logger.info(
            f'Epoch {epoch + 1}/{cfg.epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | '
            f'val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={current_lr:.6e}'
        )

        payload = {'model_state': model.state_dict(), 'epoch': epoch + 1, 'cfg': cfg.asdict(), 'num_classes': num_classes}
        save_checkpoint(payload, latest_path)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_checkpoint(payload, best_path)
        else:
            patience_counter += 1
            if cfg.early_stopping_patience > 0 and patience_counter >= cfg.early_stopping_patience:
                logger.info('Early stopping triggered.')
                break

    save_loss_curve(train_losses, Path(cfg.classifier_output_dir) / 'classifier_loss_curve.png', title='Classifier Train Loss')
    save_acc_curve(train_accs, val_accs, Path(cfg.classifier_output_dir) / 'classifier_acc_curve.png', title='Classifier Accuracy')
    test_acc = evaluate(cfg, str(best_path))
    logger.info(f'Best val_acc={best_val_acc:.4f}, test_acc={test_acc:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None)
    parser.add_argument('--scheduler', type=str, default=None, choices=['plateau', 'none'])
    parser.add_argument('--scheduler-patience', type=int, default=None)
    parser.add_argument('--scheduler-factor', type=float, default=None)
    parser.add_argument('--early-stopping-patience', type=int, default=None)
    parser.add_argument('--no-aug', action='store_true')
    args = parser.parse_args()

    cfg = make_config(args.dataset)
    if args.epochs is not None: cfg.epochs = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.lr is not None: cfg.learning_rate = args.lr
    if args.weight_decay is not None: cfg.weight_decay = args.weight_decay
    if args.scheduler is not None: cfg.scheduler_name = args.scheduler
    if args.scheduler_patience is not None: cfg.scheduler_patience = args.scheduler_patience
    if args.scheduler_factor is not None: cfg.scheduler_factor = args.scheduler_factor
    if args.early_stopping_patience is not None: cfg.early_stopping_patience = args.early_stopping_patience
    if args.no_aug: cfg.use_augmentation = False
    train(cfg)
