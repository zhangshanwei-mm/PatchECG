"""Metric and threshold utilities for BRITS experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def find_balanced_accuracy_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> np.ndarray:
    """Match the reference search over thresholds 0.01, ..., 0.99."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_score.ndim == 1:
        y_score = y_score[:, None]
    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} versus {y_score.shape}")

    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    candidates = np.linspace(0.01, 0.99, 99)
    for label_index in range(y_true.shape[1]):
        target = y_true[:, label_index]
        if np.unique(target).size < 2:
            continue
        best_score = -np.inf
        best_threshold = 0.5
        for threshold in candidates:
            prediction = (y_score[:, label_index] >= threshold).astype(np.uint8)
            score = balanced_accuracy_score(target, prediction)
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        thresholds[label_index] = best_threshold
    return thresholds


def multilabel_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: Sequence[float],
    label_names: Sequence[str],
    evaluated_indices: Iterable[int] | None = None,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_score = np.asarray(y_score, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} versus {y_score.shape}")
    if y_true.shape[1] != len(label_names) or thresholds.shape != (len(label_names),):
        raise ValueError("Label names or thresholds do not match output dimension.")
    prediction = (y_score >= thresholds[None, :]).astype(np.uint8)
    if evaluated_indices is None:
        evaluated_indices = range(y_true.shape[1])
    evaluated_indices = tuple(int(index) for index in evaluated_indices)

    per_class = []
    valid_aurocs = []
    for index, label in enumerate(label_names):
        positives = int(y_true[:, index].sum())
        negatives = int(len(y_true) - positives)
        auroc = None
        if positives > 0 and negatives > 0:
            auroc = float(roc_auc_score(y_true[:, index], y_score[:, index]))
            if index in evaluated_indices:
                valid_aurocs.append(auroc)
        per_class.append(
            {
                "label_index": index,
                "label": label,
                "n_samples": int(len(y_true)),
                "positive_samples": positives,
                "negative_samples": negatives,
                "auroc": auroc,
                "threshold": float(thresholds[index]),
                "f1": float(
                    f1_score(
                        y_true[:, index],
                        prediction[:, index],
                        zero_division=0,
                    )
                ),
                "included_in_macro_auroc": index in evaluated_indices and auroc is not None,
            }
        )

    selected_true = y_true[:, evaluated_indices]
    selected_prediction = prediction[:, evaluated_indices]
    return {
        "n_samples": int(len(y_true)),
        "macro_auroc": float(np.mean(valid_aurocs)) if valid_aurocs else None,
        "macro_f1": float(
            f1_score(
                selected_true,
                selected_prediction,
                average="macro",
                zero_division=0,
            )
        ),
        "micro_f1": float(
            f1_score(
                selected_true,
                selected_prediction,
                average="micro",
                zero_division=0,
            )
        ),
        "per_class": per_class,
    }


def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.uint8).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    prediction = (y_score >= float(threshold)).astype(np.uint8)
    if np.unique(y_true).size < 2:
        auroc = None
        auprc = None
    else:
        auroc = float(roc_auc_score(y_true, y_score))
        auprc = float(average_precision_score(y_true, y_score))
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "n_samples": int(len(y_true)),
        "positive_samples": int(y_true.sum()),
        "negative_samples": int(len(y_true) - y_true.sum()),
        "threshold": float(threshold),
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y_true, prediction)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def summarize_metrics(records: Sequence[dict], keys: Sequence[str]) -> dict:
    summary = {}
    for key in keys:
        values = np.asarray(
            [record[key] for record in records if record.get(key) is not None],
            dtype=np.float64,
        )
        if values.size == 0:
            summary[key] = {"mean": None, "std": None, "n": 0}
        else:
            summary[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "n": int(values.size),
            }
    return summary


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_ready(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
