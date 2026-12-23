#!/usr/bin/env python3
"""Build a temporary, memory-mappable PTB-XL cache for parallel v2 training."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchecg_paths as paths

import argparse
import ast
import json

import numpy as np
import pandas as pd


PTBXL_DIR = paths.PTBXL
OURS_REFERENCE_SRC = paths.MODELS
LABELS = (
    "NORM", "LAFB/LPFB", "IRBBB", "ILBBB", "CLBBB", "CRBBB",
    "_AVB", "IVCD", "WPW", "LVH", "RVH", "LAO/LAE", "RAO/RAE",
    "SEHYP", "AMI", "IMI", "LMI", "PMI", "ISCA", "ISCI", "ISC_",
    "STTC", "NST_",
)
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptbxl-dir", type=Path, default=PTBXL_DIR)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def validate_cache(cache_dir: Path) -> bool:
    paths = {
        "signals": cache_dir / "signals.npy",
        "labels": cache_dir / "labels.npy",
        "strat_folds": cache_dir / "strat_folds.npy",
        "metadata": cache_dir / "metadata.json",
    }
    if not all(path.is_file() for path in paths.values()):
        return False
    signals = np.load(paths["signals"], mmap_mode="r", allow_pickle=False)
    labels = np.load(paths["labels"], mmap_mode="r", allow_pickle=False)
    strat_folds = np.load(paths["strat_folds"], mmap_mode="r", allow_pickle=False)
    expected_n = signals.shape[0]
    return (
        signals.shape == (expected_n, 1000, 12)
        and labels.shape == (expected_n, len(LABELS))
        and strat_folds.shape == (expected_n,)
        and expected_n > 21000
        and set(np.unique(strat_folds).tolist()) == set(range(1, 11))
    )


def atomic_save_array(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.stem + ".tmp.npy")
    try:
        np.save(temporary, array, allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and validate_cache(args.cache_dir):
        print(f"Using valid existing cache: {args.cache_dir}")
        return

    database_csv = args.ptbxl_dir / "ptbxl_database.csv"
    statements_csv = args.ptbxl_dir / "scp_statements.csv"
    if not database_csv.is_file() or not statements_csv.is_file():
        raise FileNotFoundError(f"PTB-XL files are missing under {args.ptbxl_dir}")

    reference_text = str(OURS_REFERENCE_SRC)
    if reference_text not in sys.path:
        sys.path.insert(0, reference_text)
    from new_utils import aggregate_diagnostic, load_raw_data  # pylint: disable=import-error,import-outside-toplevel

    metadata = pd.read_csv(database_csv, index_col="ecg_id")
    metadata["scp_codes"] = metadata["scp_codes"].apply(ast.literal_eval)
    diagnostic_labels = metadata["scp_codes"].apply(aggregate_diagnostic, args=(args.ptbxl_dir,))

    print(f"Loading {len(metadata)} PTB-XL records at 100 Hz...")
    signals = load_raw_data(metadata, 100, str(args.ptbxl_dir) + "/")
    signals = np.asarray(signals, dtype=np.float32)
    if signals.shape != (len(metadata), 1000, 12):
        raise ValueError(f"Unexpected PTB-XL signal shape: {signals.shape}")
    if not np.isfinite(signals).all():
        raise ValueError("PTB-XL source signals contain NaN or infinite values.")

    labels = np.zeros((len(metadata), len(LABELS)), dtype=np.uint8)
    for row_index, row_labels in enumerate(diagnostic_labels):
        unknown = sorted(set(row_labels) - set(LABEL_TO_INDEX))
        if unknown:
            raise ValueError(f"Unknown labels at row {row_index}: {unknown}")
        for label in row_labels:
            labels[row_index, LABEL_TO_INDEX[label]] = 1
    strat_folds = metadata["strat_fold"].to_numpy(dtype=np.uint8, copy=True)

    atomic_save_array(args.cache_dir / "ecg_ids.npy", metadata.index.to_numpy(dtype=np.int64))
    atomic_save_array(args.cache_dir / "signals.npy", signals)
    atomic_save_array(args.cache_dir / "labels.npy", labels)
    atomic_save_array(args.cache_dir / "strat_folds.npy", strat_folds)

    fold_summary = {}
    valid = labels.sum(axis=1) > 0
    for fold in range(1, 11):
        fold_mask = strat_folds == fold
        fold_summary[str(fold)] = {
            "total": int(fold_mask.sum()),
            "with_diagnostic_label": int((fold_mask & valid).sum()),
            "without_diagnostic_label": int((fold_mask & ~valid).sum()),
        }
    cache_metadata = {
        "source": str(args.ptbxl_dir),
        "sampling_rate_hz": 100,
        "signals_shape": list(signals.shape),
        "labels": list(LABELS),
        "fold_summary": fold_summary,
    }
    metadata_path = args.cache_dir / "metadata.json"
    metadata_tmp = args.cache_dir / "metadata.tmp.json"
    try:
        metadata_tmp.write_text(
            json.dumps(cache_metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        metadata_tmp.replace(metadata_path)
    finally:
        metadata_tmp.unlink(missing_ok=True)

    if not validate_cache(args.cache_dir):
        raise RuntimeError("The newly written PTB-XL cache failed validation.")
    print(f"Cache ready: {args.cache_dir}")
    print(json.dumps(fold_summary, indent=2))


if __name__ == "__main__":
    main()
