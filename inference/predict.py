from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch

from config import ExperimentConfig
from models.cnn_classifier import build_classifier
from utils.checkpoint import load_checkpoint
from utils.label_maps import get_label_map


def load_classifier_model(checkpoint_path: str | Path, num_classes: int, device: str):
    model = build_classifier(num_classes=num_classes).to(device)
    state = load_checkpoint(checkpoint_path, map_location=device)
    model.load_state_dict(state['model_state'])
    model.eval()
    return model


@torch.no_grad()
def predict_single(model, image_tensor: torch.Tensor, dataset_name: str, topk: int = 5) -> Dict:
    label_map = get_label_map(dataset_name)
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    logits = model(image_tensor)
    probs = torch.softmax(logits, dim=1)
    values, indices = torch.topk(probs, k=min(topk, probs.shape[1]), dim=1)
    topk_pairs = []
    for score, idx in zip(values[0].tolist(), indices[0].tolist()):
        topk_pairs.append({'label': idx, 'character': label_map.id_to_char(idx), 'probability': float(score)})
    pred_idx = int(indices[0, 0].item())
    return {
        'logits': logits[0].detach().cpu().tolist(),
        'probs': probs[0].detach().cpu().tolist(),
        'topk': topk_pairs,
        'predicted_label': pred_idx,
        'predicted_character': label_map.id_to_char(pred_idx),
    }
