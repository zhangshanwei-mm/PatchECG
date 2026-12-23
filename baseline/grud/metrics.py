#!/usr/bin/env python3
"""Metrics shared by training and external evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _has_both_classes(values: np.ndarray) -> bool:
    return np.unique(np.asarray(values).astype(np.int64)).size == 2


def find_optimal_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    grid: Iterable[float] = np.linspace(0.01, 0.99, 99),
) -> np.ndarray:
    """Choose thresholds on validation data using balanced accuracy."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.ndim == 1:
        labels = labels[:, None]
    if scores.ndim == 1:
        scores = scores[:, None]
    if labels.shape != scores.shape:
        raise ValueError(f"Shape mismatch: labels={labels.shape}, scores={scores.shape}")
    thresholds = np.full(labels.shape[1], 0.5, dtype=np.float64)
    grid_values = tuple(float(value) for value in grid)
    for column in range(labels.shape[1]):
        y_true = labels[:, column].astype(np.int64)
        if not _has_both_classes(y_true):
            continue
        best_score = -np.inf
        best_threshold = 0.5
        for threshold in grid_values:
            predicted = (scores[:, column] > threshold).astype(np.int64)
            candidate = balanced_accuracy_score(y_true, predicted)
            if candidate > best_score:
                best_score = candidate
                best_threshold = threshold
        thresholds[column] = best_threshold
    return thresholds


def multilabel_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: Sequence[float],
    label_names: Sequence[str],
) -> Tuple[Dict[str, float], pd.DataFrame]:
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if labels.shape != scores.shape:
        raise ValueError(f"Shape mismatch: labels={labels.shape}, scores={scores.shape}")
    if labels.shape[1] != len(label_names) or len(thresholds) != len(label_names):
        raise ValueError("Labels, names, and thresholds must have matching dimensions.")
    predictions = (scores >= thresholds[None, :]).astype(np.int64)

    rows = []
    valid_aurocs = []
    valid_auprcs = []
    for index, name in enumerate(label_names):
        y_true = labels[:, index]
        y_score = scores[:, index]
        y_pred = predictions[:, index]
        positives = int(y_true.sum())
        negatives = int(len(y_true) - positives)
        if _has_both_classes(y_true):
            auroc = float(roc_auc_score(y_true, y_score))
            auprc = float(average_precision_score(y_true, y_score))
            valid_aurocs.append(auroc)
            valid_auprcs.append(auprc)
        else:
            auroc = float("nan")
            auprc = float("nan")
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
        true_negative, false_positive, false_negative, true_positive = matrix.ravel()
        specificity = (
            float(true_negative / (true_negative + false_positive))
            if true_negative + false_positive
            else float("nan")
        )
        rows.append(
            {
                "label_index": index,
                "label": name,
                "n_samples": int(len(y_true)),
                "positive_samples": positives,
                "negative_samples": negatives,
                "threshold": float(thresholds[index]),
                "auroc": auroc,
                "auprc": auprc,
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "sensitivity": float(
                    recall_score(y_true, y_pred, zero_division=0)
                ),
                "specificity": specificity,
                "precision": float(
                    precision_score(y_true, y_pred, zero_division=0)
                ),
            }
        )

    summary = {
        "n_samples": int(len(labels)),
        "n_outputs": int(labels.shape[1]),
        "n_auroc_outputs": int(len(valid_aurocs)),
        "macro_auroc": float(np.mean(valid_aurocs)) if valid_aurocs else float("nan"),
        "macro_auprc": float(np.mean(valid_auprcs)) if valid_auprcs else float("nan"),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, predictions, average="micro", zero_division=0)),
    }
    return summary, pd.DataFrame(rows)


def binary_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    scores = np.asarray(scores).reshape(-1).astype(np.float64)
    if len(labels) != len(scores):
        raise ValueError("Binary labels and scores must have the same length.")
    predictions = (scores >= float(threshold)).astype(np.int64)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    sensitivity = (
        float(true_positive / (true_positive + false_negative))
        if true_positive + false_negative
        else float("nan")
    )
    specificity = (
        float(true_negative / (true_negative + false_positive))
        if true_negative + false_positive
        else float("nan")
    )
    return {
        "n_samples": int(len(labels)),
        "positive_samples": int(labels.sum()),
        "negative_samples": int(len(labels) - labels.sum()),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(labels, scores))
        if _has_both_classes(labels)
        else float("nan"),
        "auprc": float(average_precision_score(labels, scores))
        if np.any(labels == 1)
        else float("nan"),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions))
        if _has_both_classes(labels)
        else float("nan"),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tp": int(true_positive),
        "tn": int(true_negative),
        "fp": int(false_positive),
        "fn": int(false_negative),
    }
