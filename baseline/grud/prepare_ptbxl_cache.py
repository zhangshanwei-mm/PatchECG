#!/usr/bin/env python3
"""Prepare one memory-mapped PTB-XL cache inside the GRU-D directory."""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import wfdb

from config import (
    CACHE_DIR,
    LABELS,
    LABEL_TO_INDEX,
    N_FEATURES,
    N_STEPS,
    PTBXL_DIR,
    create_output_directories,
    ensure_inside_root,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def cache_paths() -> Dict[str, Path]:
    return {
        "signals": CACHE_DIR / "signals.npy",
        "subclass_labels": CACHE_DIR / "subclass_labels.npy",
        "af_labels": CACHE_DIR / "af_labels.npy",
        "strat_folds": CACHE_DIR / "strat_folds.npy",
        "ecg_ids": CACHE_DIR / "ecg_ids.npy",
        "metadata": CACHE_DIR / "metadata.json",
    }


def validate_existing(paths: Dict[str, Path], expected_n: int) -> bool:
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        signals = np.load(paths["signals"], mmap_mode="r", allow_pickle=False)
        subclass_labels = np.load(
            paths["subclass_labels"], mmap_mode="r", allow_pickle=False
        )
        af_labels = np.load(paths["af_labels"], mmap_mode="r", allow_pickle=False)
        folds = np.load(paths["strat_folds"], mmap_mode="r", allow_pickle=False)
        ecg_ids = np.load(paths["ecg_ids"], mmap_mode="r", allow_pickle=False)
        valid = (
            signals.shape == (expected_n, N_STEPS, N_FEATURES)
            and subclass_labels.shape == (expected_n, len(LABELS))
            and af_labels.shape == (expected_n,)
            and folds.shape == (expected_n,)
            and ecg_ids.shape == (expected_n,)
            and set(np.unique(folds).tolist()) == set(range(1, 11))
        )
        with paths["metadata"].open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        return bool(valid and metadata.get("n_samples") == expected_n)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def atomic_save_numpy(path: Path, array: np.ndarray) -> None:
    ensure_inside_root(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    create_output_directories()
    database_csv = PTBXL_DIR / "ptbxl_database.csv"
    statements_csv = PTBXL_DIR / "scp_statements.csv"
    if not database_csv.is_file() or not statements_csv.is_file():
        raise FileNotFoundError(f"PTB-XL v1.0.3 is incomplete under {PTBXL_DIR}")

    database = pd.read_csv(database_csv, index_col="ecg_id")
    n_samples = len(database)
    paths = cache_paths()
    if validate_existing(paths, n_samples) and not args.force:
        print(f"Validated existing PTB-XL cache with {n_samples} samples: {CACHE_DIR}")
        return

    statements = pd.read_csv(statements_csv, index_col=0)
    diagnostic = statements[statements["diagnostic"] == 1]
    database["scp_codes"] = database["scp_codes"].apply(ast.literal_eval)

    subclass_labels = np.zeros((n_samples, len(LABELS)), dtype=np.uint8)
    af_labels = np.zeros(n_samples, dtype=np.uint8)
    without_subclass = 0
    for row_index, codes in enumerate(database["scp_codes"]):
        subclasses: List[str] = []
        for code in codes:
            if code in diagnostic.index:
                subclass = diagnostic.loc[code, "diagnostic_subclass"]
                if pd.notna(subclass):
                    subclasses.append(str(subclass))
        unique_subclasses = sorted(set(subclasses))
        unknown = sorted(set(unique_subclasses) - set(LABEL_TO_INDEX))
        if unknown:
            raise ValueError(
                f"Unknown diagnostic subclasses at row {row_index}: {unknown}"
            )
        if not unique_subclasses:
            without_subclass += 1
        for subclass in unique_subclasses:
            subclass_labels[row_index, LABEL_TO_INDEX[subclass]] = 1
        af_labels[row_index] = int("AFIB" in codes)

    strat_folds = database["strat_fold"].to_numpy(dtype=np.uint8, copy=True)
    ecg_ids = database.index.to_numpy(dtype=np.int32, copy=True)

    signal_path = paths["signals"]
    ensure_inside_root(signal_path)
    temporary_signal_path = signal_path.with_name(signal_path.name + ".tmp.npy")
    start_time = time.time()
    print(
        f"Reading {n_samples} PTB-XL 100-Hz records into {temporary_signal_path}",
        flush=True,
    )
    try:
        signal_memmap = np.lib.format.open_memmap(
            temporary_signal_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, N_STEPS, N_FEATURES),
        )
        for row_index, relative_path in enumerate(database["filename_lr"]):
            signal, _metadata = wfdb.rdsamp(str(PTBXL_DIR / relative_path))
            signal = np.asarray(signal, dtype=np.float32)
            if signal.shape != (N_STEPS, N_FEATURES):
                raise ValueError(
                    f"Record {relative_path} has shape {signal.shape}, expected "
                    f"{(N_STEPS, N_FEATURES)}"
                )
            if not np.isfinite(signal).all():
                raise ValueError(f"Record {relative_path} contains non-finite values.")
            signal_memmap[row_index] = signal
            if (row_index + 1) % 1000 == 0 or row_index + 1 == n_samples:
                print(f"loaded={row_index + 1}/{n_samples}", flush=True)
        signal_memmap.flush()
        del signal_memmap
        os.replace(temporary_signal_path, signal_path)
    finally:
        temporary_signal_path.unlink(missing_ok=True)

    atomic_save_numpy(paths["subclass_labels"], subclass_labels)
    atomic_save_numpy(paths["af_labels"], af_labels)
    atomic_save_numpy(paths["strat_folds"], strat_folds)
    atomic_save_numpy(paths["ecg_ids"], ecg_ids)

    fold_summary = {}
    has_subclass = subclass_labels.sum(axis=1) > 0
    for fold in range(1, 11):
        fold_mask = strat_folds == fold
        fold_summary[str(fold)] = {
            "total": int(fold_mask.sum()),
            "with_subclass": int((fold_mask & has_subclass).sum()),
            "without_subclass": int((fold_mask & ~has_subclass).sum()),
            "af_positive": int(af_labels[fold_mask].sum()),
        }
    metadata = {
        "source": str(PTBXL_DIR),
        "n_samples": n_samples,
        "signal_shape": [n_samples, N_STEPS, N_FEATURES],
        "sampling_rate_hz": 100,
        "labels": list(LABELS),
        "subclass_labeled_samples": int(has_subclass.sum()),
        "subclass_unlabeled_samples": int(without_subclass),
        "af_positive_samples": int(af_labels.sum()),
        "fold_summary": fold_summary,
        "elapsed_seconds": time.time() - start_time,
    }
    metadata_path = paths["metadata"]
    temporary_metadata = metadata_path.with_name(metadata_path.name + ".tmp")
    try:
        with temporary_metadata.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_metadata, metadata_path)
    finally:
        temporary_metadata.unlink(missing_ok=True)

    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)
    print(f"PTB-XL cache ready: {CACHE_DIR}", flush=True)


if __name__ == "__main__":
    main()
