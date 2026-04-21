import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ece_score(labels: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    labels = labels.astype(np.float32)
    probs = probs.astype(np.float32)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(len(labels))
    score = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        if right == 1.0:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)
        if not mask.any():
            continue
        score += abs(labels[mask].mean() - probs[mask].mean()) * (mask.sum() / total)
    return float(score)


def binary_entropy(prob: np.ndarray) -> np.ndarray:
    prob = np.clip(prob, 1e-6, 1.0 - 1e-6)
    return -(prob * np.log(prob) + (1.0 - prob) * np.log(1.0 - prob))


def compute_classification_metrics(labels: np.ndarray, probs: np.ndarray):
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds)),
        "ece": float(ece_score(labels, probs)),
        "brier": float(np.mean((probs - labels) ** 2)),
        "nll": float(
            np.mean(
                -(
                    labels * np.log(np.clip(probs, 1e-6, 1.0))
                    + (1 - labels) * np.log(np.clip(1 - probs, 1e-6, 1.0))
                )
            )
        ),
    }
    try:
        metrics["auroc"] = float(roc_auc_score(labels, probs))
    except Exception:
        metrics["auroc"] = float("nan")
    return metrics
