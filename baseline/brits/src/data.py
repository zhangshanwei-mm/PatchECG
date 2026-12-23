"""Data preparation, observation masks, deltas, and datasets."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from constants import FOLD_SPLITS, N_FEATURES, N_STEPS


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_ptbxl_cache(cache_dir: Path, mmap_mode: str = "r") -> dict:
    required = {
        "signals": cache_dir / "signals.npy",
        "diagnostic_labels": cache_dir / "diagnostic_labels.npy",
        "af_labels": cache_dir / "af_labels.npy",
        "strat_folds": cache_dir / "strat_folds.npy",
        "ecg_ids": cache_dir / "ecg_ids.npy",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "PTB-XL cache is incomplete. Run prepare_cache.py first. Missing: "
            + ", ".join(missing)
        )
    arrays = {
        name: np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
        for name, path in required.items()
    }
    n_samples = arrays["signals"].shape[0]
    if arrays["signals"].shape != (n_samples, N_STEPS, N_FEATURES):
        raise ValueError(f"Unexpected signal cache shape: {arrays['signals'].shape}")
    if arrays["diagnostic_labels"].shape != (n_samples, 23):
        raise ValueError(
            f"Unexpected diagnostic label shape: {arrays['diagnostic_labels'].shape}"
        )
    if arrays["af_labels"].shape != (n_samples,):
        raise ValueError(f"Unexpected AF label shape: {arrays['af_labels'].shape}")
    if arrays["strat_folds"].shape != (n_samples,):
        raise ValueError(f"Unexpected fold shape: {arrays['strat_folds'].shape}")
    return arrays


def split_indices(
    strat_folds: np.ndarray,
    fold: int,
    eligible: Optional[np.ndarray] = None,
) -> dict:
    if fold not in FOLD_SPLITS:
        raise ValueError(f"fold must be in {sorted(FOLD_SPLITS)}, got {fold}")
    if eligible is None:
        eligible = np.ones(len(strat_folds), dtype=bool)
    eligible = np.asarray(eligible, dtype=bool)
    validation_fold = FOLD_SPLITS[fold]["validation"]
    test_fold = FOLD_SPLITS[fold]["test"]
    validation = np.flatnonzero(eligible & (strat_folds == validation_fold))
    test = np.flatnonzero(eligible & (strat_folds == test_fold))
    train = np.flatnonzero(
        eligible
        & (strat_folds != validation_fold)
        & (strat_folds != test_fold)
    )
    return {
        "train": train,
        "validation": validation,
        "test": test,
        "validation_fold": validation_fold,
        "test_fold": test_fold,
    }


def generate_ecg_layout(
    row_data: np.ndarray,
    layout: int,
    length: int = N_STEPS,
) -> np.ndarray:
    """Reproduce new_utils.gen_true_ecg_layout without mutating the source."""
    observed = np.asarray(row_data, dtype=np.float32)
    if observed.shape != (length, N_FEATURES):
        raise ValueError(f"Expected [{length}, {N_FEATURES}], got {observed.shape}")
    data = observed.copy()

    if layout in (0, 1, 2):
        quarter = length // 4
        data[quarter:, 0:3] = np.nan
        data[:quarter, 3:6] = np.nan
        data[2 * quarter :, 3:6] = np.nan
        data[: 2 * quarter, 6:9] = np.nan
        data[3 * quarter :, 6:9] = np.nan
        data[: 3 * quarter, 9:12] = np.nan
        if layout >= 1:
            data[:, 1] = observed[:, 1]
        if layout == 2:
            data[:, 6] = observed[:, 6]
        return data

    if layout in (3, 4):
        half = length // 2
        data[half:, 0:6] = np.nan
        data[:half, 6:12] = np.nan
        if layout == 4:
            data[:, 1] = observed[:, 1]
        return data

    if layout == 5:
        return data

    raise ValueError("Layout 6 is a seeded per-sample mixture of layouts 0-5.")


def make_layout_ids(number_of_samples: int, layout: int, seed: int) -> np.ndarray:
    if layout == 6:
        return np.random.default_rng(seed).integers(
            0, 6, size=number_of_samples, dtype=np.int64
        )
    if layout not in range(6):
        raise ValueError(f"layout must be 0-6, got {layout}")
    return np.full(number_of_samples, layout, dtype=np.int64)


def add_random_contiguous_missingness(
    row_data: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reproduce new_utils.add_mask: 0-80% one contiguous gap per lead."""
    data = np.asarray(row_data, dtype=np.float32).copy()
    if data.shape != (N_STEPS, N_FEATURES):
        raise ValueError(f"Expected [{N_STEPS}, {N_FEATURES}], got {data.shape}")
    missing_lengths = rng.integers(0, 9, size=N_FEATURES) * (N_STEPS // 10)
    for lead, missing_length in enumerate(missing_lengths.tolist()):
        if missing_length == 0:
            continue
        start = int(rng.integers(0, N_STEPS - missing_length))
        data[start : start + missing_length, lead] = np.nan
    return data


def normalize_observed(signal: np.ndarray) -> np.ndarray:
    """Per-record global normalization over observed values, matching the reference."""
    signal = np.asarray(signal, dtype=np.float32).copy()
    finite = np.isfinite(signal)
    if not finite.any():
        raise ValueError("ECG has no observed values.")
    mean = float(np.nanmean(signal))
    std = float(np.nanstd(signal))
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 1e-8:
        raise ValueError(f"Invalid normalization statistics: mean={mean}, std={std}")
    signal[finite] = (signal[finite] - mean) / std
    return signal


def calculate_deltas(observed_mask: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of PyPOTS data.utils._parse_delta_torch."""
    mask = np.asarray(observed_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got {mask.shape}")
    n_steps, n_features = mask.shape
    time = np.arange(n_steps, dtype=np.float32)[:, None]
    observed_at = np.where(mask, time, -1.0)
    last_observed = np.maximum.accumulate(observed_at, axis=0)
    previous = np.empty_like(last_observed, dtype=np.float32)
    previous[0] = -1.0
    previous[1:] = last_observed[:-1]
    deltas = np.where(previous >= 0.0, time - previous, time)
    deltas[0] = 0.0
    return np.broadcast_to(deltas, (n_steps, n_features)).copy().astype(np.float32)


def prepare_brits_sample(signal: np.ndarray) -> dict:
    signal = normalize_observed(signal)
    observed_mask = np.isfinite(signal)
    values = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32,
        copy=False,
    )
    forward_mask = observed_mask.astype(np.float32)
    forward_delta = calculate_deltas(observed_mask)
    backward_values = np.ascontiguousarray(values[::-1])
    backward_mask = np.ascontiguousarray(forward_mask[::-1])
    backward_delta = calculate_deltas(observed_mask[::-1])
    return {
        "forward": {
            "X": torch.from_numpy(np.ascontiguousarray(values)),
            "missing_mask": torch.from_numpy(np.ascontiguousarray(forward_mask)),
            "deltas": torch.from_numpy(np.ascontiguousarray(forward_delta)),
        },
        "backward": {
            "X": torch.from_numpy(backward_values),
            "missing_mask": torch.from_numpy(backward_mask),
            "deltas": torch.from_numpy(np.ascontiguousarray(backward_delta)),
        },
    }


class ECGDataset(Dataset):
    """PTB-XL or external ECGs converted to PyPOTS BRITS inputs."""

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        indices: Optional[Sequence[int]] = None,
        mode: str = "fixed",
        layout_ids: Optional[Sequence[int]] = None,
        seed: int = 0,
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.indices = (
            np.arange(len(signals), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        self.mode = mode
        self.seed = int(seed)
        self.epoch = 0
        if mode not in {"train", "fixed"}:
            raise ValueError(f"Unknown dataset mode: {mode}")
        if mode == "fixed":
            if layout_ids is None:
                self.layout_ids = None
            else:
                self.layout_ids = np.asarray(layout_ids, dtype=np.int64)
                if len(self.layout_ids) != len(self.indices):
                    raise ValueError("Each fixed sample must have one layout id.")
        else:
            self.layout_ids = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        source_index = int(self.indices[item])
        signal = np.array(
            self.signals[source_index],
            dtype=np.float32,
            copy=True,
        )
        if signal.shape != (N_STEPS, N_FEATURES):
            raise ValueError(f"Unexpected signal shape: {signal.shape}")

        if self.mode == "train":
            item_seed = (
                self.seed
                + self.epoch * 1_000_003
                + source_index * 9_176
            ) % (2**63 - 1)
            signal = add_random_contiguous_missingness(
                signal,
                np.random.default_rng(item_seed),
            )
        elif self.layout_ids is not None:
            signal = generate_ecg_layout(signal, int(self.layout_ids[item]))

        sample = prepare_brits_sample(signal)
        label = np.asarray(self.labels[source_index], dtype=np.float32)
        if label.ndim == 0:
            label = label.reshape(1)
        sample["y"] = torch.from_numpy(np.ascontiguousarray(label))
        sample["source_index"] = torch.tensor(source_index, dtype=torch.long)
        return sample
