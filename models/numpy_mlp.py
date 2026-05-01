from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


@dataclass
class NumpyMLPConfig:
    input_dim: int = 784
    hidden_dim: int = 256
    output_dim: int = 62
    learning_rate: float = 0.05
    seed: int = 42


class NumpyMLP:
    """Two-layer MLP for principle reproduction.

    Math:
    h = ReLU(X W1 + b1)
    z = h W2 + b2
    p = softmax(z)
    L = -1/N * sum log p[y]
    """

    def __init__(self, cfg: NumpyMLPConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.W1 = rng.normal(0, np.sqrt(2 / cfg.input_dim), size=(cfg.input_dim, cfg.hidden_dim)).astype(np.float32)
        self.b1 = np.zeros((1, cfg.hidden_dim), dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2 / cfg.hidden_dim), size=(cfg.hidden_dim, cfg.output_dim)).astype(np.float32)
        self.b2 = np.zeros((1, cfg.output_dim), dtype=np.float32)

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0)

    @staticmethod
    def relu_grad(x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(np.float32)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def forward(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        h1 = self.relu(z1)
        z2 = h1 @ self.W2 + self.b2
        probs = self.softmax(z2)
        return {'X': X, 'z1': z1, 'h1': h1, 'z2': z2, 'probs': probs}

    def compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        n = y.shape[0]
        clipped = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        return float(-np.log(clipped).mean())

    def backward(self, cache: Dict[str, np.ndarray], y: np.ndarray) -> Dict[str, np.ndarray]:
        X, z1, h1, probs = cache['X'], cache['z1'], cache['h1'], cache['probs']
        n = y.shape[0]
        dz2 = probs.copy()
        dz2[np.arange(n), y] -= 1.0
        dz2 /= n
        dW2 = h1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * self.relu_grad(z1)
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)
        return {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        lr = self.cfg.learning_rate
        self.W1 -= lr * grads['dW1']
        self.b1 -= lr * grads['db1']
        self.W2 -= lr * grads['dW2']
        self.b2 -= lr * grads['db2']

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.forward(X)['probs']
        return probs.argmax(axis=1)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, cfg=self.cfg.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> 'NumpyMLP':
        data = np.load(path, allow_pickle=True)
        cfg = NumpyMLPConfig(**dict(data['cfg'].item()))
        model = cls(cfg)
        model.W1 = data['W1']
        model.b1 = data['b1']
        model.W2 = data['W2']
        model.b2 = data['b2']
        return model
