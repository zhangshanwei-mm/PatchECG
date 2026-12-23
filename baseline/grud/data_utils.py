#!/usr/bin/env python3
"""Data loading, missingness simulation, and preprocessing utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import (
    CACHE_DIR,
    EXPECTED_SUBCLASS_SPLIT_COUNTS,
    FOLD_PAIRS,
    N_FEATURES,
    N_STEPS,
)


class PTBXLDataset(Dataset):
    """Memory-mapped PTB-XL records selected by integer indices."""

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        indices: Sequence[int],
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int):
        source_index = int(self.indices[item])
        signal = np.array(
            self.signals[source_index], dtype=np.float32, copy=True
        )
        label = np.array(self.labels[source_index], dtype=np.float32, copy=True)
        return torch.from_numpy(signal), torch.from_numpy(label), source_index


class ArrayDataset(Dataset):
    """Simple evaluation dataset backed by in-memory arrays."""

    def __init__(self, signals: np.ndarray, labels: np.ndarray) -> None:
        if len(signals) != len(labels):
            raise ValueError("Signals and labels must have the same sample count.")
        self.signals = np.asarray(signals, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)

    def __len__(self) -> int:
        return int(len(self.signals))

    def __getitem__(self, item: int):
        return (
            torch.from_numpy(np.array(self.signals[item], copy=True)),
            torch.from_numpy(np.array(self.labels[item], copy=True)),
            int(item),
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_cache(
    cache_dir: Path = CACHE_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = {
        "signals": cache_dir / "signals.npy",
        "subclass_labels": cache_dir / "subclass_labels.npy",
        "af_labels": cache_dir / "af_labels.npy",
        "strat_folds": cache_dir / "strat_folds.npy",
        "ecg_ids": cache_dir / "ecg_ids.npy",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "PTB-XL cache is incomplete. Run prepare_ptbxl_cache.py first. "
            f"Missing: {missing}"
        )
    signals = np.load(paths["signals"], mmap_mode="r", allow_pickle=False)
    subclass_labels = np.load(
        paths["subclass_labels"], mmap_mode="r", allow_pickle=False
    )
    af_labels = np.load(paths["af_labels"], mmap_mode="r", allow_pickle=False)
    strat_folds = np.load(paths["strat_folds"], mmap_mode="r", allow_pickle=False)
    ecg_ids = np.load(paths["ecg_ids"], mmap_mode="r", allow_pickle=False)
    n_samples = len(signals)
    if not all(
        len(array) == n_samples
        for array in (subclass_labels, af_labels, strat_folds, ecg_ids)
    ):
        raise ValueError("Cached PTB-XL arrays have inconsistent sample counts.")
    if signals.shape[1:] != (N_STEPS, N_FEATURES):
        raise ValueError(f"Unexpected cached signal shape: {signals.shape}")
    return signals, subclass_labels, af_labels, strat_folds, ecg_ids


def split_indices(
    task: str,
    fold: int,
    subclass_labels: np.ndarray,
    strat_folds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if task not in {"subclasses", "af"}:
        raise ValueError(f"Unsupported task: {task}")
    if fold not in FOLD_PAIRS:
        raise ValueError(f"Fold must be one of {sorted(FOLD_PAIRS)}, got {fold}")
    test_fold, validation_fold = FOLD_PAIRS[fold]
    eligible = np.ones(len(strat_folds), dtype=bool)
    if task == "subclasses":
        eligible = np.asarray(subclass_labels).sum(axis=1) > 0
    train = np.flatnonzero(
        eligible
        & (np.asarray(strat_folds) != test_fold)
        & (np.asarray(strat_folds) != validation_fold)
    )
    validation = np.flatnonzero(
        eligible & (np.asarray(strat_folds) == validation_fold)
    )
    test = np.flatnonzero(eligible & (np.asarray(strat_folds) == test_fold))
    if task == "subclasses":
        observed = (len(train), len(validation), len(test))
        expected = EXPECTED_SUBCLASS_SPLIT_COUNTS[fold]
        if observed != expected:
            raise ValueError(
                f"Subclass split count mismatch for fold {fold}: "
                f"observed={observed}, expected={expected}"
            )
    return train, validation, test


def layout_observation_masks(
    length: int = N_STEPS,
) -> np.ndarray:
    """Return the six masks implemented by reference new_utils.py."""
    if length % 4:
        raise ValueError("ECG length must be divisible by four for layout masks.")
    masks = np.zeros((6, length, N_FEATURES), dtype=bool)
    quarter = length // 4
    masks[0, 0:quarter, 0:3] = True
    masks[0, quarter : 2 * quarter, 3:6] = True
    masks[0, 2 * quarter : 3 * quarter, 6:9] = True
    masks[0, 3 * quarter : length, 9:12] = True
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


def apply_layouts(
    signals: torch.Tensor,
    layout_ids: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply one of the six paper-ECG layouts to each sample in a batch."""
    if signals.ndim != 3 or signals.shape[1:] != (N_STEPS, N_FEATURES):
        raise ValueError(f"Expected [batch, 1000, 12], got {tuple(signals.shape)}")
    if layout_ids.ndim != 1 or len(layout_ids) != len(signals):
        raise ValueError("Each signal must have one layout id.")
    if torch.any((layout_ids < 0) | (layout_ids > 5)):
        raise ValueError("Concrete layout ids must be between 0 and 5.")
    if masks is None:
        masks = torch.from_numpy(layout_observation_masks()).to(signals.device)
    selected = masks.index_select(0, layout_ids.to(dtype=torch.long))
    return signals.masked_fill(~selected, float("nan"))


def random_segment_mask(
    signals: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Match reference add_mask(): one 0%-80% missing segment per lead."""
    if signals.ndim != 3:
        raise ValueError(f"Expected a three-dimensional batch, got {signals.shape}")
    batch, length, features = signals.shape
    if length != N_STEPS or features != N_FEATURES:
        raise ValueError(f"Expected [batch, 1000, 12], got {tuple(signals.shape)}")
    ratio_units = torch.randint(
        low=0,
        high=9,
        size=(batch, features),
        generator=generator,
        device=signals.device,
    )
    missing_lengths = ratio_units * (length // 10)
    available_starts = (length - missing_lengths).clamp_min(1)
    starts = torch.floor(
        torch.rand(
            (batch, features),
            generator=generator,
            device=signals.device,
        )
        * available_starts
    ).to(torch.long)
    time = torch.arange(length, device=signals.device).view(1, length, 1)
    starts = starts.unsqueeze(1)
    stops = starts + missing_lengths.unsqueeze(1)
    missing = (time >= starts) & (time < stops)
    return signals.masked_fill(missing, float("nan"))


def normalize_observed(signals: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-record z-score normalization while retaining NaN missing values."""
    if signals.ndim != 3:
        raise ValueError(f"Expected [batch, time, features], got {signals.shape}")
    observed = torch.isfinite(signals)
    counts = observed.sum(dim=(1, 2), keepdim=True).clamp_min(1)
    filled = torch.nan_to_num(signals, nan=0.0, posinf=0.0, neginf=0.0)
    means = filled.sum(dim=(1, 2), keepdim=True) / counts
    centered = torch.where(observed, signals - means, torch.zeros_like(signals))
    variances = centered.square().sum(dim=(1, 2), keepdim=True) / counts
    standard_deviations = variances.sqrt().clamp_min(eps)
    normalized = centered / standard_deviations
    return normalized.masked_fill(~observed, float("nan"))


@torch.no_grad()
def estimate_empirical_mean(
    batches: Iterable,
    device: torch.device,
    max_batches: int = 0,
) -> torch.Tensor:
    """Estimate feature means from complete, normalized training records."""
    total = torch.zeros(N_FEATURES, dtype=torch.float64, device=device)
    count = torch.zeros(N_FEATURES, dtype=torch.float64, device=device)
    for batch_index, (signals, _labels, _indices) in enumerate(batches):
        signals = normalize_observed(signals.to(device, non_blocking=True))
        observed = torch.isfinite(signals)
        total += torch.nan_to_num(signals, nan=0.0).double().sum(dim=(0, 1))
        count += observed.double().sum(dim=(0, 1))
        if max_batches and batch_index + 1 >= max_batches:
            break
    return (total / count.clamp_min(1.0)).float()


def fixed_random_layout_ids(sample_count: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.choice(np.arange(6), size=sample_count, replace=True).astype(np.int64)


def collate_layout_ids(
    source_indices: torch.Tensor,
    all_layout_ids: np.ndarray,
    index_to_position: Optional[Dict[int, int]] = None,
) -> torch.Tensor:
    """Map source indices to deterministic layout ids."""
    indices = source_indices.detach().cpu().numpy().astype(np.int64)
    if index_to_position is None:
        positions = indices
    else:
        positions = np.asarray([index_to_position[int(i)] for i in indices])
    return torch.from_numpy(np.asarray(all_layout_ids[positions], dtype=np.int64))
