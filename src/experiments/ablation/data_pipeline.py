#!/usr/bin/env python3
"""PTB-XL datasets with fixed splits, fixed layouts, and 1000-to-1024 masking."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from experiment_config import (
    CACHE_DIR,
    EFFECTIVE_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    EXPECTED_SPLIT_COUNTS,
    FOLD_PAIRS,
    MICRO_BATCH_SIZE,
    NUM_WORKERS,
    REFERENCE_SRC,
    ExperimentConfig,
)


_REFERENCE_TEXT = str(REFERENCE_SRC)
if _REFERENCE_TEXT not in sys.path:
    sys.path.insert(0, _REFERENCE_TEXT)
from new_utils import add_mask, gen_true_ecg_layout  # noqa: E402


@dataclass
class FoldData:
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    validation_layouts: np.ndarray
    test_layouts: np.ndarray


def normalize_pad_patch(
    signal: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    signal = np.asarray(signal, dtype=np.float32)
    if signal.shape != (12, 1000):
        raise ValueError(f"Expected [12, 1000], got {signal.shape}")
    finite = np.isfinite(signal)
    if not finite.any():
        raise ValueError("No finite ECG values remain after missing simulation")
    mean = float(np.nanmean(signal))
    std = float(np.nanstd(signal))
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid normalization statistics mean={mean}, std={std}")
    normalized = (signal - mean) / std

    padded = np.full((12, 1024), np.nan, dtype=np.float32)
    padded[:, :1000] = normalized
    structural = np.zeros((12, 1024), dtype=np.bool_)
    structural[:, :1000] = True
    number_of_patches = 1024 // patch_size
    patches = padded.reshape(12, number_of_patches, patch_size)
    structural_patches = structural.reshape(12, number_of_patches, patch_size)
    return (
        np.ascontiguousarray(patches, dtype=np.float32),
        np.ascontiguousarray(structural_patches, dtype=np.bool_),
    )


class TrainingDataset(Dataset):
    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        ecg_ids: np.ndarray,
        indices: Sequence[int],
        patch_size: int,
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.ecg_ids = ecg_ids
        self.indices = np.asarray(indices, dtype=np.int64)
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        source_index = int(self.indices[index])
        signal = np.array(self.signals[source_index], dtype=np.float32, copy=True).T
        signal = add_mask(signal)
        patches, structural = normalize_pad_patch(signal, self.patch_size)
        label = np.array(self.labels[source_index], dtype=np.float32, copy=True)
        ecg_id = int(self.ecg_ids[source_index])
        return (
            torch.from_numpy(patches),
            torch.from_numpy(structural),
            torch.from_numpy(label),
            torch.tensor(ecg_id, dtype=torch.int32),
        )


class FixedLayoutDataset(Dataset):
    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        ecg_ids: np.ndarray,
        indices: Sequence[int],
        layouts: Sequence[int],
        patch_size: int,
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.ecg_ids = ecg_ids
        self.indices = np.asarray(indices, dtype=np.int64)
        self.layouts = np.asarray(layouts, dtype=np.uint8)
        self.patch_size = patch_size
        if len(self.indices) != len(self.layouts):
            raise ValueError("Each validation/test sample requires one fixed layout")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        source_index = int(self.indices[index])
        row_major = np.array(
            self.signals[source_index], dtype=np.float32, copy=True
        )
        layout_signal = gen_true_ecg_layout(
            row_major,
            length=1000,
            layout=int(self.layouts[index]),
        )
        patches, structural = normalize_pad_patch(
            np.asarray(layout_signal, dtype=np.float32).T,
            self.patch_size,
        )
        label = np.array(self.labels[source_index], dtype=np.float32, copy=True)
        ecg_id = int(self.ecg_ids[source_index])
        return (
            torch.from_numpy(patches),
            torch.from_numpy(structural),
            torch.from_numpy(label),
            torch.tensor(ecg_id, dtype=torch.int32),
        )


def make_loader(
    dataset: Dataset,
    batch_size: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )


def load_fold_data(
    config: ExperimentConfig,
    fold: int,
    device: torch.device,
    smoke: bool = False,
) -> FoldData:
    cache = CACHE_DIR / "ptbxl"
    required = {
        "signals": cache / "signals.npy",
        "labels": cache / "labels.npy",
        "strat_folds": cache / "strat_folds.npy",
        "ecg_ids": cache / "ecg_ids.npy",
        "layouts": cache / f"fixed_layouts_fold_{fold}.npz",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing cache files: {missing}")

    signals = np.load(required["signals"], mmap_mode="r", allow_pickle=False)
    labels = np.load(required["labels"], mmap_mode="r", allow_pickle=False)
    strat_folds = np.load(required["strat_folds"], mmap_mode="r", allow_pickle=False)
    ecg_ids = np.load(required["ecg_ids"], mmap_mode="r", allow_pickle=False)
    layouts = np.load(required["layouts"], allow_pickle=False)

    validation_fold, test_fold = FOLD_PAIRS[fold]
    valid = labels.sum(axis=1) > 0
    train_indices = np.flatnonzero(
        valid
        & (strat_folds != validation_fold)
        & (strat_folds != test_fold)
    )
    validation_indices = np.flatnonzero(valid & (strat_folds == validation_fold))
    test_indices = np.flatnonzero(valid & (strat_folds == test_fold))
    counts = (len(train_indices), len(validation_indices), len(test_indices))
    if counts != EXPECTED_SPLIT_COUNTS[fold]:
        raise ValueError(
            f"Fold {fold} split counts {counts} != {EXPECTED_SPLIT_COUNTS[fold]}"
        )
    if not np.array_equal(validation_indices, layouts["validation_indices"]):
        raise ValueError("Cached validation indices do not match the fold definition")
    if not np.array_equal(test_indices, layouts["test_indices"]):
        raise ValueError("Cached test indices do not match the fold definition")

    # Match the reference's batch_size=64, drop_last=True exactly while using
    # micro-batches of 32 and two-step gradient accumulation.
    usable = (len(train_indices) // EFFECTIVE_BATCH_SIZE) * EFFECTIVE_BATCH_SIZE
    train_indices = train_indices[:usable]
    if smoke:
        train_indices = train_indices[:MICRO_BATCH_SIZE]
        validation_indices = validation_indices[:EVAL_BATCH_SIZE]
        test_indices = test_indices[:EVAL_BATCH_SIZE]
        validation_layouts = layouts["validation_layouts"][:EVAL_BATCH_SIZE]
        test_layouts = layouts["test_layouts"][:EVAL_BATCH_SIZE]
    else:
        validation_layouts = layouts["validation_layouts"]
        test_layouts = layouts["test_layouts"]

    train_dataset = TrainingDataset(
        signals, labels, ecg_ids, train_indices, config.patch_size
    )
    validation_dataset = FixedLayoutDataset(
        signals,
        labels,
        ecg_ids,
        validation_indices,
        validation_layouts,
        config.patch_size,
    )
    test_dataset = FixedLayoutDataset(
        signals,
        labels,
        ecg_ids,
        test_indices,
        test_layouts,
        config.patch_size,
    )
    return FoldData(
        train_loader=make_loader(train_dataset, MICRO_BATCH_SIZE, device),
        validation_loader=make_loader(validation_dataset, EVAL_BATCH_SIZE, device),
        test_loader=make_loader(test_dataset, EVAL_BATCH_SIZE, device),
        train_indices=np.asarray(train_indices),
        validation_indices=np.asarray(validation_indices),
        test_indices=np.asarray(test_indices),
        validation_layouts=np.asarray(validation_layouts),
        test_layouts=np.asarray(test_layouts),
    )
