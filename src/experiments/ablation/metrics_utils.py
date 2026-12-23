#!/usr/bin/env python3
"""Validation-selected thresholds and complete multi-label metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from experiment_config import LABELS


def per_class_auroc(labels: np.ndarray, scores: np.ndarray) -> List[float]:
    values: List[float] = []
    for class_index in range(labels.shape[1]):
        truth = labels[:, class_index]
        if np.unique(truth).size != 2:
            values.append(float("nan"))
        else:
            values.append(float(roc_auc_score(truth, scores[:, class_index])))
    return values


def optimal_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    thresholds = np.full(labels.shape[1], 0.5, dtype=np.float64)
    balanced_accuracies = np.full(labels.shape[1], np.nan, dtype=np.float64)
    candidates = np.linspace(0.01, 0.99, 99)
    for class_index in range(labels.shape[1]):
        truth = labels[:, class_index]
        if np.unique(truth).size != 2:
            continue
        best_score = -np.inf
        best_threshold = 0.5
        for threshold in candidates:
            predictions = (scores[:, class_index] > threshold).astype(np.uint8)
            value = balanced_accuracy_score(truth, predictions)
            if value > best_score:
                best_score = value
                best_threshold = float(threshold)
        thresholds[class_index] = best_threshold
        balanced_accuracies[class_index] = best_score
    return thresholds, balanced_accuracies


def compute_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: Sequence[float],
) -> Tuple[Dict[str, float], List[Dict[str, float | str]]]:
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    thresholds_array = np.asarray(thresholds, dtype=np.float64)
    if labels.shape != scores.shape:
        raise ValueError(f"Label/score shape mismatch: {labels.shape} vs {scores.shape}")
    if labels.shape[1] != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} classes, got {labels.shape[1]}")
    if thresholds_array.shape != (len(LABELS),):
        raise ValueError(f"Threshold shape is {thresholds_array.shape}")

    predictions = (scores > thresholds_array.reshape(1, -1)).astype(np.uint8)
    class_aurocs = per_class_auroc(labels, scores)
    class_f1 = f1_score(
        labels,
        predictions,
        average=None,
        labels=list(range(len(LABELS))),
        zero_division=0,
    )
    metrics = {
        "macro_auroc": float(np.nanmean(class_aurocs)),
        "micro_auroc": float(roc_auc_score(labels, scores, average="micro")),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(labels, predictions, average="micro", zero_division=0)
        ),
    }
    per_class: List[Dict[str, float | str]] = []
    for index, label in enumerate(LABELS):
        per_class.append(
            {
                "class_index": index,
                "class_name": label,
                "auroc": float(class_aurocs[index]),
                "f1": float(class_f1[index]),
                "threshold": float(thresholds_array[index]),
                "positive_count": int(labels[:, index].sum()),
                "sample_count": int(labels.shape[0]),
            }
        )
    return metrics, per_class


def validation_selection_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, List[Dict[str, float | str]]]:
    thresholds, balanced = optimal_thresholds(labels, scores)
    metrics, per_class = compute_metrics(labels, scores, thresholds)
    for row, balanced_accuracy in zip(per_class, balanced):
        row["validation_balanced_accuracy"] = float(balanced_accuracy)
    return metrics, thresholds, per_class
