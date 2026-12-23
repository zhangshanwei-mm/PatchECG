#!/usr/bin/env python3
"""Build the only persistent PTB-XL cache used by the BRITS experiments."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pypots
import wfdb
from tqdm import tqdm

from constants import _paths
from constants import CACHE_DIR, LABELS, LABEL_TO_INDEX, PTBXL_DIR
from metrics import atomic_write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl-dir", type=Path, default=PTBXL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=_paths.CACHE)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def atomic_save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".tmp.npy")
    try:
        np.save(temporary, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_cache(cache_dir: Path) -> bool:
    paths = {
        "signals": cache_dir / "signals.npy",
        "diagnostic_labels": cache_dir / "diagnostic_labels.npy",
        "af_labels": cache_dir / "af_labels.npy",
        "strat_folds": cache_dir / "strat_folds.npy",
        "ecg_ids": cache_dir / "ecg_ids.npy",
        "metadata": cache_dir / "metadata.json",
    }
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        signals = np.load(paths["signals"], mmap_mode="r", allow_pickle=False)
        diagnostic = np.load(
            paths["diagnostic_labels"], mmap_mode="r", allow_pickle=False
        )
        af = np.load(paths["af_labels"], mmap_mode="r", allow_pickle=False)
        folds = np.load(paths["strat_folds"], mmap_mode="r", allow_pickle=False)
        ecg_ids = np.load(paths["ecg_ids"], mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return False
    n_samples = signals.shape[0]
    return (
        n_samples > 21_000
        and signals.shape == (n_samples, 1000, 12)
        and diagnostic.shape == (n_samples, len(LABELS))
        and af.shape == (n_samples,)
        and folds.shape == (n_samples,)
        and ecg_ids.shape == (n_samples,)
        and set(np.unique(folds).tolist()) == set(range(1, 11))
    )


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and validate_cache(args.cache_dir):
        print(f"Using valid existing cache: {args.cache_dir}")
        return

    database_path = args.ptbxl_dir / "ptbxl_database.csv"
    statements_path = args.ptbxl_dir / "scp_statements.csv"
    if not database_path.is_file() or not statements_path.is_file():
        raise FileNotFoundError(f"PTB-XL metadata is missing under {args.ptbxl_dir}")

    metadata = pd.read_csv(database_path, index_col="ecg_id")
    metadata["scp_codes_dict"] = metadata["scp_codes"].map(ast.literal_eval)
    statements = pd.read_csv(statements_path, index_col=0)
    statements = statements[statements["diagnostic"] == 1]
    valid_codes = set(statements.index)

    diagnostic = np.zeros((len(metadata), len(LABELS)), dtype=np.uint8)
    af_labels = np.zeros(len(metadata), dtype=np.uint8)
    for row_index, codes in enumerate(metadata["scp_codes_dict"]):
        row_labels = {
            str(statements.loc[code, "diagnostic_subclass"])
            for code in codes
            if code in valid_codes
        }
        unknown = sorted(row_labels - set(LABEL_TO_INDEX))
        if unknown:
            raise ValueError(f"Unknown diagnostic subclasses at row {row_index}: {unknown}")
        for label in row_labels:
            diagnostic[row_index, LABEL_TO_INDEX[label]] = 1
        af_labels[row_index] = int("AFIB" in codes)

    strat_folds = metadata["strat_fold"].to_numpy(dtype=np.uint8, copy=True)
    ecg_ids = metadata.index.to_numpy(dtype=np.int64, copy=True)

    signal_path = args.cache_dir / "signals.npy"
    temporary_signal_path = args.cache_dir / "signals.tmp.npy"
    if temporary_signal_path.exists():
        temporary_signal_path.unlink()
    signal_memmap = np.lib.format.open_memmap(
        temporary_signal_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(metadata), 1000, 12),
    )
    try:
        for index, filename in enumerate(
            tqdm(metadata["filename_lr"], desc="Loading PTB-XL at 100 Hz")
        ):
            signal, _ = wfdb.rdsamp(str(args.ptbxl_dir / filename))
            signal = np.asarray(signal, dtype=np.float32)
            if signal.shape != (1000, 12):
                raise ValueError(
                    f"Unexpected signal shape for {filename}: {signal.shape}"
                )
            if not np.isfinite(signal).all():
                raise ValueError(f"Non-finite source values in {filename}")
            signal_memmap[index] = signal
        signal_memmap.flush()
        del signal_memmap
        os.replace(temporary_signal_path, signal_path)
    except Exception:
        del signal_memmap
        temporary_signal_path.unlink(missing_ok=True)
        raise

    atomic_save(args.cache_dir / "diagnostic_labels.npy", diagnostic)
    atomic_save(args.cache_dir / "af_labels.npy", af_labels)
    atomic_save(args.cache_dir / "strat_folds.npy", strat_folds)
    atomic_save(args.cache_dir / "ecg_ids.npy", ecg_ids)

    fold_summary = {}
    has_diagnostic = diagnostic.sum(axis=1) > 0
    for fold in range(1, 11):
        selected = strat_folds == fold
        fold_summary[str(fold)] = {
            "total": int(selected.sum()),
            "with_diagnostic_label": int((selected & has_diagnostic).sum()),
            "without_diagnostic_label": int((selected & ~has_diagnostic).sum()),
            "af_positive": int(af_labels[selected].sum()),
            "af_negative": int(selected.sum() - af_labels[selected].sum()),
        }
    cache_metadata = {
        "source": str(args.ptbxl_dir),
        "sampling_rate_hz": 100,
        "signals_shape": [len(metadata), 1000, 12],
        "diagnostic_labels": list(LABELS),
        "af_definition": "AFIB key present in ptbxl_database.scp_codes",
        "pypots_version": getattr(pypots, "__version__", "unknown"),
        "fold_summary": fold_summary,
    }
    atomic_write_json(args.cache_dir / "metadata.json", cache_metadata)

    if not validate_cache(args.cache_dir):
        raise RuntimeError("Newly created PTB-XL cache failed validation.")
    print(json.dumps(cache_metadata, indent=2))
    print(f"Cache ready: {args.cache_dir}")


if __name__ == "__main__":
    main()
