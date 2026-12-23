#!/usr/bin/env python3
"""Shared utilities for the reproducible Chaoyang-400 five-fold evaluation."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import hashlib
import json
import os
import random
from typing import Dict, Iterable, Mapping, Sequence, Tuple

sys.dont_write_bytecode = True

import h5py
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import Dataset


ROOT = paths.OUTPUT / "chaoyang"
CODE_ROOT = Path(__file__).resolve().parent
CHECKPOINT_ROOT = paths.env("AF_CHECKPOINTS", ROOT / "checkpoints")
LOG_ROOT = ROOT / "logs"
PREDICTION_ROOT = ROOT / "predictions"
RESULT_ROOT = ROOT / "results"
TRAINING_ROOT = ROOT / "training"
RUNTIME_ROOT = ROOT / "runtime"

CACHE_ROOT = paths.CACHE
SIGNALS_PATH = CACHE_ROOT / "signals.npy"
LABELS_PATH = CACHE_ROOT / "af_labels.npy"
FOLDS_PATH = CACHE_ROOT / "strat_folds.npy"
ECG_IDS_PATH = CACHE_ROOT / "ecg_ids.npy"

OURS_SOURCE = paths.MODELS
FOUNDER_ROOT = paths.MODELS / "ecgfounder"
FOUNDER_CHECKPOINT = paths.FOUNDER / "12_lead_ECGFounder.pth"
SIMMTM_ROOT = paths.BASELINE / "SimMTM-main/SimMTM_Classification"
MEDFORMER_ROOT = paths.BASELINE / "Medformer-main"
TIMEXER_ROOT = paths.BASELINE / "TimeXer-main"
SAITS_ROOT = paths.BASELINE / "SAITS-main"
SAITS_CHECKPOINT = paths.env("SAITS", paths.BASELINE_MODELS / "SAITS-main" / (
    "NIPS_results/ptb_SAITS_base/models/2025-02-05_T18:51:50/"
    "model_trainStep_2555_valStep_365_imputationMAE_0.0149"
))
BRITS_ROOT = paths.BASELINE / "brits"
GRUD_ROOT = paths.BASELINE / "grud"

CHAOYANG_FILES = (
    (paths.CHAOYANG / "chaoyan_AF_6x2.h5", 1),
    (paths.CHAOYANG / "chaoyan_AF_12x1.h5", 1),
    (paths.CHAOYANG / "chaoyan_NAF.h5", 0),
)

FOLD_SPLITS: Mapping[int, Tuple[int, int]] = {
    1: (1, 2),
    2: (3, 4),
    3: (5, 6),
    4: (7, 8),
    5: (9, 10),
}
METHODS: Tuple[str, ...] = (
    "PatchECG",
    "ECGFounder",
    "SimMTM",
    "SimMTM-KNN",
    "SimMTM-SAITS",
    "Medformer",
    "TimeXer",
    "BRITS",
    "GRU-D",
)
METHOD_SLUGS: Mapping[str, str] = {
    "PatchECG": "patchecg",
    "ECGFounder": "ecgfounder",
    "SimMTM": "simmtm",
    "SimMTM-KNN": "simmtm_knn",
    "SimMTM-SAITS": "simmtm_saits",
    "Medformer": "medformer",
    "TimeXer": "timexer",
    "BRITS": "brits",
    "GRU-D": "grud",
}
METRIC_KEYS: Tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "auroc",
)
BASE_SEED = 20261005


class IndexedDataset(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray, indices: Sequence[int]):
        self.signals = signals
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, position: int):
        source = int(self.indices[position])
        signal = np.array(self.signals[source], dtype=np.float32, copy=True)
        label = float(np.asarray(self.labels[source]).reshape(-1)[0])
        return torch.from_numpy(signal), torch.tensor(label, dtype=torch.float32), source


def ensure_directories() -> None:
    for path in (CODE_ROOT, CHECKPOINT_ROOT, LOG_ROOT, PREDICTION_ROOT, RESULT_ROOT, TRAINING_ROOT, RUNTIME_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def assert_allowed_write(path: Path) -> Path:
    resolved = Path(path).resolve()
    root = ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Refusing write outside evaluation root: {resolved}")
    return resolved


def add_sys_path(path: Path) -> None:
    value = str(path.resolve())
    if value not in sys.path:
        sys.path.insert(0, value)


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def load_ptbxl(mmap_mode: str = "r") -> Dict[str, np.ndarray]:
    paths = (SIGNALS_PATH, LABELS_PATH, FOLDS_PATH, ECG_IDS_PATH)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing PTB-XL cache files: {missing}")
    arrays = {
        "signals": np.load(SIGNALS_PATH, mmap_mode=mmap_mode, allow_pickle=False),
        "labels": np.load(LABELS_PATH, mmap_mode=mmap_mode, allow_pickle=False),
        "folds": np.load(FOLDS_PATH, mmap_mode=mmap_mode, allow_pickle=False),
        "ecg_ids": np.load(ECG_IDS_PATH, mmap_mode=mmap_mode, allow_pickle=False),
    }
    if arrays["signals"].shape != (21799, 1000, 12):
        raise ValueError(f"Unexpected PTB-XL signal shape: {arrays['signals'].shape}")
    if np.asarray(arrays["labels"]).reshape(-1).shape != (21799,):
        raise ValueError(f"Unexpected AF label shape: {arrays['labels'].shape}")
    return arrays


def split_indices(folds: np.ndarray, fold: int) -> Dict[str, np.ndarray]:
    if fold not in FOLD_SPLITS:
        raise ValueError(f"fold must be 1..5, got {fold}")
    validation_fold, test_fold = FOLD_SPLITS[fold]
    values = np.asarray(folds).reshape(-1)
    train = np.flatnonzero(~np.isin(values, (validation_fold, test_fold)))
    validation = np.flatnonzero(values == validation_fold)
    test = np.flatnonzero(values == test_fold)
    if len(train) + len(validation) + len(test) != len(values):
        raise AssertionError("Fold split lost records")
    return {"train": train, "validation": validation, "test": test}


def safe_identifier_array(values: np.ndarray) -> np.ndarray:
    """Return identifiers as a pickle-free one-dimensional Unicode array."""
    flattened = np.asarray(values).reshape(-1)
    converted = []
    for value in flattened:
        if isinstance(value, (bytes, np.bytes_)):
            converted.append(bytes(value).decode("utf-8"))
        else:
            converted.append(str(value))
    width = max((len(value) for value in converted), default=1)
    return np.asarray(converted, dtype=f"<U{width}")


def load_chaoyang() -> Dict[str, np.ndarray]:
    signals = []
    labels = []
    numbers = []
    sources = []
    for path, label in CHAOYANG_FILES:
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as handle:
            values = np.asarray(handle["data"][:], dtype=np.float32)
            ids = (
                safe_identifier_array(handle["numbers"][:])
                if "numbers" in handle
                else safe_identifier_array(np.arange(len(values)))
            )
        if values.shape[1:] == (12, 1000):
            values = np.moveaxis(values, 1, 2)
        if values.shape[1:] != (1000, 12):
            raise ValueError(f"Unexpected Chaoyang shape in {path}: {values.shape}")
        signals.append(values)
        labels.append(np.full(len(values), label, dtype=np.int64))
        numbers.append(ids)
        sources.extend([path.name] * len(values))
    x = np.concatenate(signals, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(labels, axis=0)
    if x.shape != (400, 1000, 12) or int(y.sum()) != 200:
        raise ValueError(f"Chaoyang cohort mismatch: signals={x.shape}, positives={y.sum()}")
    missing = ~np.isfinite(x)
    return {
        "signals": x,
        "labels": y,
        "numbers": np.concatenate(numbers, axis=0),
        "sources": np.asarray(sources),
        "missing_mask_sha256": np.asarray(hashlib.sha256(np.packbits(missing).tobytes()).hexdigest()),
    }


def layout_observation_masks(length: int = 1000) -> np.ndarray:
    if length % 4:
        raise ValueError("length must be divisible by four")
    masks = np.zeros((6, length, 12), dtype=bool)
    quarter = length // 4
    masks[0, 0:quarter, 0:3] = True
    masks[0, quarter : 2 * quarter, 3:6] = True
    masks[0, 2 * quarter : 3 * quarter, 6:9] = True
    masks[0, 3 * quarter :, 9:12] = True
    masks[1] = masks[0]
    masks[1, :, 1] = True
    masks[2] = masks[1]
    masks[2, :, 6] = True
    half = length // 2
    masks[3, :half, 0:6] = True
    masks[3, half:, 6:12] = True
    masks[4] = masks[3]
    masks[4, :, 1] = True
    masks[5, :, :] = True
    return masks


def fixed_layout_ids(sample_count: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.choice(np.arange(6), size=sample_count, replace=True).astype(np.int64)


def apply_layouts(signals: torch.Tensor, layout_ids: torch.Tensor) -> torch.Tensor:
    masks = torch.from_numpy(layout_observation_masks()).to(signals.device)
    selected = masks.index_select(0, layout_ids.long().to(signals.device))
    return signals.masked_fill(~selected, float("nan"))


def random_segment_mask(signals: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    batch, length, features = signals.shape
    if (length, features) != (1000, 12):
        raise ValueError(f"Expected [B,1000,12], got {signals.shape}")
    units = torch.randint(0, 9, (batch, features), generator=generator, device=signals.device)
    lengths = units * 100
    starts = torch.floor(
        torch.rand((batch, features), generator=generator, device=signals.device)
        * (length - lengths).clamp_min(1)
    ).long()
    time = torch.arange(length, device=signals.device).view(1, length, 1)
    missing = (time >= starts.unsqueeze(1)) & (time < (starts + lengths).unsqueeze(1))
    return signals.masked_fill(missing, float("nan"))


def normalize_observed_torch(signals: torch.Tensor) -> torch.Tensor:
    observed = torch.isfinite(signals)
    counts = observed.sum(dim=(1, 2), keepdim=True).clamp_min(1)
    filled = torch.nan_to_num(signals, nan=0.0, posinf=0.0, neginf=0.0)
    means = filled.sum(dim=(1, 2), keepdim=True) / counts
    centered = torch.where(observed, signals - means, torch.zeros_like(signals))
    variances = centered.square().sum(dim=(1, 2), keepdim=True) / counts
    normalized = centered / variances.sqrt().clamp_min(1e-6)
    return normalized.masked_fill(~observed, float("nan"))


def normalize_observed_numpy(signals: np.ndarray) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float32)
    observed = np.isfinite(values)
    counts = observed.sum(axis=(1, 2), keepdims=True).clip(min=1)
    filled = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    means = filled.sum(axis=(1, 2), keepdims=True) / counts
    centered = np.where(observed, values - means, 0.0)
    variances = (centered * centered).sum(axis=(1, 2), keepdims=True) / counts
    normalized = centered / np.sqrt(np.maximum(variances, 1e-12))
    return np.where(observed, normalized, np.nan).astype(np.float32, copy=False)


def find_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    labels = np.asarray(y_true).reshape(-1).astype(np.int64)
    scores = np.asarray(y_score).reshape(-1)
    candidates = np.arange(0.01, 1.00, 0.01, dtype=np.float64)
    balanced = []
    for threshold in candidates:
        prediction = scores >= threshold
        tp = np.sum((labels == 1) & prediction)
        fn = np.sum((labels == 1) & ~prediction)
        tn = np.sum((labels == 0) & ~prediction)
        fp = np.sum((labels == 0) & prediction)
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        balanced.append((sensitivity + specificity) / 2.0)
    balanced = np.asarray(balanced)
    maxima = np.flatnonzero(np.isclose(balanced, balanced.max()))
    chosen = maxima[np.argmin(np.abs(candidates[maxima] - 0.5))]
    return float(candidates[chosen])


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float | int]:
    labels = np.asarray(y_true).reshape(-1).astype(np.int64)
    scores = np.asarray(y_score).reshape(-1).astype(np.float64)
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError(f"Invalid labels/scores: {labels.shape}, {scores.shape}")
    prediction = (scores >= float(threshold)).astype(np.int64)
    tp = int(np.sum((labels == 1) & (prediction == 1)))
    tn = int(np.sum((labels == 0) & (prediction == 0)))
    fp = int(np.sum((labels == 0) & (prediction == 1)))
    fn = int(np.sum((labels == 1) & (prediction == 0)))
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": float(recall_score(labels, prediction, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "auroc": float(roc_auc_score(labels, scores)),
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": int(len(labels)),
        "positives": int(labels.sum()),
        "negatives": int(len(labels) - labels.sum()),
    }


def checkpoint_path(model: str, fold: int) -> Path:
    return CHECKPOINT_ROOT / model / f"fold{fold}.pt"


def result_paths(method: str, fold: int) -> Tuple[Path, Path]:
    slug = METHOD_SLUGS[method]
    return RESULT_ROOT / "folds" / slug / f"fold{fold}.json", PREDICTION_ROOT / slug / f"fold{fold}.npz"


def result_complete(method: str, fold: int) -> bool:
    json_path, npz_path = result_paths(method, fold)
    return json_path.is_file() and npz_path.is_file()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path = assert_allowed_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path = assert_allowed_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_torch_save(path: Path, payload: Mapping[str, object]) -> None:
    path = assert_allowed_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, path)


def save_fold_result(
    method: str,
    fold: int,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    checkpoint: Path,
    cohort: Mapping[str, np.ndarray],
    protocol: Mapping[str, object],
) -> None:
    json_path, npz_path = result_paths(method, fold)
    metrics = binary_metrics(labels, scores, threshold)
    payload = {
        "complete": True,
        "method": method,
        "fold": int(fold),
        "metrics": metrics,
        "checkpoint": str(checkpoint),
        "cohort": {
            "name": "Chaoyang Hospital external test set",
            "n": 400,
            "positives": 200,
            "negatives": 200,
            "missing_mask_sha256": str(cohort["missing_mask_sha256"].item()),
        },
        "protocol": dict(protocol),
    }
    atomic_write_npz(
        npz_path,
        labels=np.asarray(labels, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float32),
        predictions=(np.asarray(scores).reshape(-1) >= threshold).astype(np.int64),
        threshold=np.asarray(threshold, dtype=np.float32),
        numbers=np.asarray(cohort["numbers"]),
        sources=np.asarray(cohort["sources"]),
    )
    atomic_write_json(json_path, payload)


def state_to_cpu(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def iter_batches(length: int, batch_size: int) -> Iterable[Tuple[int, int]]:
    for start in range(0, length, batch_size):
        yield start, min(length, start + batch_size)


def torch_delta(mask: torch.Tensor) -> torch.Tensor:
    batch, steps, features = mask.shape
    times = torch.arange(steps, device=mask.device).view(1, steps, 1).expand(batch, steps, features)
    last = torch.where(mask, times, torch.full_like(times, -1)).cummax(1).values
    delta = torch.zeros(mask.shape, device=mask.device, dtype=torch.float32)
    if steps > 1:
        previous = last[:, :-1, :]
        current = torch.arange(1, steps, device=mask.device).view(1, steps - 1, 1).expand(batch, steps - 1, features)
        delta[:, 1:, :] = torch.where(previous >= 0, current - previous, current).float()
    return delta
