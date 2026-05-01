from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import ExperimentConfig
from datasets.data_utils import DATASET_CHOICES, get_data_bundle, make_config
from inference.predict import load_classifier_model
from models.numpy_mlp import NumpyMLP
from utils.metrics import compute_classification_artifacts, save_report_csv, save_summary
from utils.paths import ensure_dir, ensure_project_dirs
from utils.plotting import save_confusion_matrix
from utils.seed import set_seed


def tensor_batch_to_numpy(images, labels):
    X = images.view(images.size(0), -1).cpu().numpy().astype(np.float32)
    y = labels.cpu().numpy().astype(np.int64)
    return X, y


def build_compare_row(method_name: str, report_df: pd.DataFrame, acc: float, checkpoint_path: str) -> dict:
    macro_precision = float(report_df.loc['macro avg', 'precision']) if 'macro avg' in report_df.index else None
    macro_recall = float(report_df.loc['macro avg', 'recall']) if 'macro avg' in report_df.index else None
    macro_f1 = float(report_df.loc['macro avg', 'f1-score']) if 'macro avg' in report_df.index else None
    return {
        'method': method_name,
        'accuracy': float(acc),
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'checkpoint_path': checkpoint_path,
    }


def evaluate(cfg: ExperimentConfig, checkpoint_path: str) -> float:
    device = cfg.resolve_device()
    bundle = get_data_bundle(cfg)
    num_classes = len(bundle.label_map)
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'PyTorch classifier checkpoint not found: {ckpt_path}')

    model = load_classifier_model(ckpt_path, num_classes=num_classes, device=device)
    y_true, y_pred = [], []
    for images, labels in tqdm(bundle.test_loader, desc='Evaluate Torch CNN', leave=False):
        images = images.to(device)
        outputs = model(images)
        y_pred.extend(outputs.argmax(dim=1).detach().cpu().tolist())
        y_true.extend(labels.tolist())

    labels = [bundle.label_map.id_to_char(i) for i in range(num_classes)]
    cm, report_df, acc = compute_classification_artifacts(y_true, y_pred, labels)
    output_dir = Path(cfg.classifier_output_dir)
    ensure_dir(output_dir)
    save_confusion_matrix(cm, labels, output_dir / 'confusion_matrix.png', max_classes=None)
    save_report_csv(report_df, output_dir / 'classification_report.csv')
    save_summary(
        {'method': 'torch_cnn', 'test_accuracy': float(acc), 'num_classes': num_classes, 'checkpoint_path': str(ckpt_path)},
        output_dir / 'classifier_summary.json',
    )
    return float(acc)


def evaluate_torch_classifier(cfg: ExperimentConfig, checkpoint_path: str, output_dir: Path) -> dict:
    device = cfg.resolve_device()
    bundle = get_data_bundle(cfg)
    num_classes = len(bundle.label_map)
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'PyTorch classifier checkpoint not found: {ckpt_path}')
    model = load_classifier_model(ckpt_path, num_classes=num_classes, device=device)

    y_true, y_pred = [], []
    for images, labels in tqdm(bundle.test_loader, desc='Evaluate Torch CNN', leave=False):
        images = images.to(device)
        outputs = model(images)
        y_pred.extend(outputs.argmax(dim=1).detach().cpu().tolist())
        y_true.extend(labels.tolist())

    labels = [bundle.label_map.id_to_char(i) for i in range(num_classes)]
    cm, report_df, acc = compute_classification_artifacts(y_true, y_pred, labels)
    save_confusion_matrix(cm, labels, output_dir / 'torch_confusion_matrix.png', max_classes=None)
    save_report_csv(report_df, output_dir / 'torch_classification_report.csv')
    summary = {'method': 'torch_cnn', 'test_accuracy': float(acc), 'num_classes': num_classes, 'checkpoint_path': str(ckpt_path)}
    save_summary(summary, output_dir / 'torch_summary.json')
    return {'summary': summary, 'report_df': report_df, 'compare_row': build_compare_row('torch_cnn', report_df, acc, str(ckpt_path))}


def evaluate_numpy_classifier(cfg: ExperimentConfig, checkpoint_path: str, output_dir: Path) -> dict:
    bundle = get_data_bundle(cfg)
    num_classes = len(bundle.label_map)
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f'NumPy classifier checkpoint not found: {ckpt_path}')
    model = NumpyMLP.load(ckpt_path)

    y_true, y_pred = [], []
    for images, labels in tqdm(bundle.test_loader, desc='Evaluate NumPy MLP', leave=False):
        X, y = tensor_batch_to_numpy(images, labels)
        preds = model.predict(X)
        y_true.extend(y.tolist())
        y_pred.extend(preds.tolist())

    labels = [bundle.label_map.id_to_char(i) for i in range(num_classes)]
    cm, report_df, acc = compute_classification_artifacts(y_true, y_pred, labels)
    save_confusion_matrix(cm, labels, output_dir / 'numpy_confusion_matrix.png', max_classes=None)
    save_report_csv(report_df, output_dir / 'numpy_classification_report.csv')
    summary = {'method': 'numpy_mlp', 'test_accuracy': float(acc), 'num_classes': num_classes, 'checkpoint_path': str(ckpt_path)}
    save_summary(summary, output_dir / 'numpy_summary.json')
    return {'summary': summary, 'report_df': report_df, 'compare_row': build_compare_row('numpy_mlp', report_df, acc, str(ckpt_path))}


def evaluate_both(cfg: ExperimentConfig, torch_checkpoint: str | None = None, numpy_checkpoint: str | None = None, output_dir: str | Path | None = None):
    ensure_project_dirs(cfg)
    torch_checkpoint = torch_checkpoint or str(Path(cfg.classifier_checkpoint_dir) / cfg.classifier_checkpoint_name)
    numpy_checkpoint = numpy_checkpoint or str(Path(cfg.numpy_checkpoint_dir) / 'numpy_mlp.npz')
    output_dir = Path(output_dir) if output_dir is not None else Path('./outputs/classifier_eval_compare')
    ensure_dir(output_dir)

    results = {}
    rows = []
    results['torch'] = evaluate_torch_classifier(cfg, torch_checkpoint, output_dir)
    rows.append(results['torch']['compare_row'])

    numpy_path = Path(numpy_checkpoint)
    if numpy_path.exists():
        results['numpy'] = evaluate_numpy_classifier(cfg, numpy_checkpoint, output_dir)
        rows.append(results['numpy']['compare_row'])
    else:
        print(f'[WARN] NumPy checkpoint not found, skip NumPy evaluation: {numpy_path}')

    compare_df = pd.DataFrame(rows)
    compare_df.to_csv(output_dir / 'compare_summary.csv', index=False)
    print('Evaluation finished.')
    print(f'Results saved to: {output_dir.resolve()}')
    print(compare_df.to_string(index=False))
    results['compare_df'] = compare_df
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='clean_emnist_byclass', choices=DATASET_CHOICES)
    parser.add_argument('--torch-checkpoint', type=str, default=None)
    parser.add_argument('--numpy-checkpoint', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default='./outputs/classifier_eval_compare')
    args = parser.parse_args()
    cfg = make_config(args.dataset)
    set_seed(cfg.seed)
    evaluate_both(cfg=cfg, torch_checkpoint=args.torch_checkpoint, numpy_checkpoint=args.numpy_checkpoint, output_dir=args.output_dir)
