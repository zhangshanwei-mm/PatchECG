#!/usr/bin/env python3
"""Build the immutable PTB-XL cache and fixed five-fold missing-layout files."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import wfdb

from experiment_config import (
    BASE_SEED,
    CACHE_DIR,
    EXPECTED_SPLIT_COUNTS,
    FOLD_PAIRS,
    LABELS,
    PTBXL_DIR,
)
from runtime_utils import atomic_write_json, cache_environment, ensure_dir, sha256_file


LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
CACHE_FILES = {
    "signals": CACHE_DIR / "ptbxl" / "signals.npy",
    "labels": CACHE_DIR / "ptbxl" / "labels.npy",
    "strat_folds": CACHE_DIR / "ptbxl" / "strat_folds.npy",
    "ecg_ids": CACHE_DIR / "ptbxl" / "ecg_ids.npy",
    "metadata": CACHE_DIR / "ptbxl" / "metadata.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def atomic_save_array(path: Path, array: np.ndarray) -> None:
    ensure_dir(path.parent)
    temporary = path.with_name(path.stem + f".tmp.{os.getpid()}.npy")
    try:
        np.save(temporary, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_is_valid() -> bool:
    if not all(path.is_file() for path in CACHE_FILES.values()):
        return False
    try:
        signals = np.load(CACHE_FILES["signals"], mmap_mode="r", allow_pickle=False)
        labels = np.load(CACHE_FILES["labels"], mmap_mode="r", allow_pickle=False)
        strat_folds = np.load(
            CACHE_FILES["strat_folds"], mmap_mode="r", allow_pickle=False
        )
        ecg_ids = np.load(CACHE_FILES["ecg_ids"], mmap_mode="r", allow_pickle=False)
        expected_n = signals.shape[0]
        if not (
            signals.shape == (expected_n, 1000, 12)
            and labels.shape == (expected_n, len(LABELS))
            and strat_folds.shape == (expected_n,)
            and ecg_ids.shape == (expected_n,)
            and expected_n > 21000
            and set(np.unique(strat_folds).tolist()) == set(range(1, 11))
        ):
            return False
        for fold in FOLD_PAIRS:
            path = CACHE_DIR / "ptbxl" / f"fixed_layouts_fold_{fold}.npz"
            if not path.is_file():
                return False
            layouts = np.load(path, allow_pickle=False)
            validation_fold, test_fold = FOLD_PAIRS[fold]
            valid = labels.sum(axis=1) > 0
            if layouts["validation_layouts"].shape != (
                int(np.sum(valid & (strat_folds == validation_fold))),
            ):
                return False
            if layouts["test_layouts"].shape != (
                int(np.sum(valid & (strat_folds == test_fold))),
            ):
                return False
        return True
    except Exception:
        return False


def aggregate_labels(
    scp_codes: Dict[str, float],
    diagnostic_subclasses: pd.Series,
) -> list[str]:
    values = {
        str(diagnostic_subclasses.loc[code])
        for code in scp_codes
        if code in diagnostic_subclasses.index
    }
    return sorted(values)


def load_signals(metadata: pd.DataFrame) -> np.ndarray:
    signals = []
    total = len(metadata)
    for position, relative_name in enumerate(metadata["filename_lr"], start=1):
        signal, _ = wfdb.rdsamp(str(PTBXL_DIR / relative_name))
        signals.append(np.asarray(signal, dtype=np.float32))
        if position % 1000 == 0 or position == total:
            print(f"loaded_records={position}/{total}", flush=True)
    result = np.stack(signals, axis=0)
    if result.shape != (total, 1000, 12):
        raise ValueError(f"Unexpected PTB-XL signal shape: {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("Raw PTB-XL signals contain NaN or infinite values")
    return result


def write_fixed_layouts(labels: np.ndarray, strat_folds: np.ndarray) -> dict[str, object]:
    valid = labels.sum(axis=1) > 0
    summary: dict[str, object] = {}
    for fold, (validation_fold, test_fold) in FOLD_PAIRS.items():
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
        rng = np.random.RandomState(BASE_SEED + fold)
        validation_layouts = rng.choice(
            np.arange(6, dtype=np.uint8),
            size=len(validation_indices),
            replace=True,
        ).astype(np.uint8)
        test_layouts = rng.choice(
            np.arange(6, dtype=np.uint8),
            size=len(test_indices),
            replace=True,
        ).astype(np.uint8)
        layout_path = CACHE_DIR / "ptbxl" / f"fixed_layouts_fold_{fold}.npz"
        temporary = layout_path.with_name(
            layout_path.stem + f".tmp.{os.getpid()}.npz"
        )
        try:
            np.savez_compressed(
                temporary,
                validation_indices=validation_indices,
                test_indices=test_indices,
                validation_layouts=validation_layouts,
                test_layouts=test_layouts,
                seed=np.asarray([BASE_SEED + fold], dtype=np.int64),
            )
            os.replace(temporary, layout_path)
        finally:
            temporary.unlink(missing_ok=True)
        summary[str(fold)] = {
            "validation_strat_fold": validation_fold,
            "test_strat_fold": test_fold,
            "train_count": len(train_indices),
            "validation_count": len(validation_indices),
            "test_count": len(test_indices),
            "layout_seed": BASE_SEED + fold,
            "validation_layout_histogram": np.bincount(
                validation_layouts, minlength=6
            ).tolist(),
            "test_layout_histogram": np.bincount(
                test_layouts, minlength=6
            ).tolist(),
        }
    return summary


def main() -> None:
    args = parse_args()
    cache_environment()
    ensure_dir(CACHE_DIR / "ptbxl")
    if cache_is_valid() and not args.force:
        print(f"Using validated cache: {CACHE_DIR / 'ptbxl'}", flush=True)
        return

    database_csv = PTBXL_DIR / "ptbxl_database.csv"
    statements_csv = PTBXL_DIR / "scp_statements.csv"
    if not database_csv.is_file() or not statements_csv.is_file():
        raise FileNotFoundError(f"PTB-XL metadata missing under {PTBXL_DIR}")

    metadata = pd.read_csv(database_csv, index_col="ecg_id")
    metadata["scp_codes"] = metadata["scp_codes"].apply(ast.literal_eval)
    statements = pd.read_csv(statements_csv, index_col=0)
    diagnostic_subclasses = statements.loc[
        statements["diagnostic"] == 1, "diagnostic_subclass"
    ]

    row_labels = metadata["scp_codes"].apply(
        lambda value: aggregate_labels(value, diagnostic_subclasses)
    )
    labels = np.zeros((len(metadata), len(LABELS)), dtype=np.uint8)
    for row_index, values in enumerate(row_labels):
        unknown = sorted(set(values) - set(LABEL_TO_INDEX))
        if unknown:
            raise ValueError(f"Unknown labels at row {row_index}: {unknown}")
        for label in values:
            labels[row_index, LABEL_TO_INDEX[label]] = 1

    signals = load_signals(metadata)
    strat_folds = metadata["strat_fold"].to_numpy(dtype=np.uint8, copy=True)
    ecg_ids = metadata.index.to_numpy(dtype=np.int32, copy=True)

    atomic_save_array(CACHE_FILES["signals"], signals)
    atomic_save_array(CACHE_FILES["labels"], labels)
    atomic_save_array(CACHE_FILES["strat_folds"], strat_folds)
    atomic_save_array(CACHE_FILES["ecg_ids"], ecg_ids)
    fold_summary = write_fixed_layouts(labels, strat_folds)

    payload = {
        "source": str(PTBXL_DIR),
        "sampling_rate_hz": 100,
        "duration_seconds": 10,
        "lead_count": 12,
        "signals_shape": list(signals.shape),
        "labels_shape": list(labels.shape),
        "labels": list(LABELS),
        "database_csv_sha256": sha256_file(database_csv),
        "statements_csv_sha256": sha256_file(statements_csv),
        "folds": fold_summary,
        "normalization": "per-record nanmean/nanstd after missing simulation",
        "padding": "1000 samples right-padded to 1024; structural mask excludes 24 padded samples",
    }
    atomic_write_json(CACHE_FILES["metadata"], payload)
    if not cache_is_valid():
        raise RuntimeError("The newly generated PTB-XL cache failed validation")
    print(json.dumps(payload["folds"], indent=2), flush=True)
    print(f"CACHE_READY={CACHE_DIR / 'ptbxl'}", flush=True)


if __name__ == "__main__":
    main()
