"""Prepare a reproducible cache for PTB-XL image-to-signal ECGs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np

from constants import LABELS, N_FEATURES, N_STEPS
from data import load_ptbxl_cache


CACHE_VERSION = 1
ARRAY_FILES = {
    "signals": "signals.npy",
    "labels": "labels.npy",
    "h5_source_indices": "h5_source_indices.npy",
    "ptbxl_source_indices": "ptbxl_source_indices.npy",
    "strat_folds": "strat_folds.npy",
    "ecg_ids": "ecg_ids.npy",
}


def _atomic_save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".building")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".building")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_cache(cache_dir: Path, metadata: dict) -> dict:
    arrays = {
        name: np.load(
            cache_dir / filename,
            mmap_mode="r",
            allow_pickle=False,
        )
        for name, filename in ARRAY_FILES.items()
    }
    n_samples = int(metadata["valid_samples"])
    expected_shapes = {
        "signals": (n_samples, N_STEPS, N_FEATURES),
        "labels": (n_samples, len(LABELS)),
        "h5_source_indices": (n_samples,),
        "ptbxl_source_indices": (n_samples,),
        "strat_folds": (n_samples,),
        "ecg_ids": (n_samples,),
    }
    for name, expected in expected_shapes.items():
        if arrays[name].shape != expected:
            raise ValueError(
                f"Corrupt image-to-signal cache {name}: "
                f"{arrays[name].shape} != {expected}"
            )
    return {**arrays, "metadata": metadata}


def _cache_is_current(metadata: dict, source_h5: Path) -> bool:
    stat = source_h5.stat()
    return (
        metadata.get("cache_version") == CACHE_VERSION
        and metadata.get("source_path") == str(source_h5)
        and metadata.get("source_size_bytes") == stat.st_size
        and metadata.get("source_mtime_ns") == stat.st_mtime_ns
    )


def prepare_image_signal_cache(
    source_h5: Path,
    cache_dir: Path,
    ptbxl_cache_dir: Path,
    force: bool = False,
    block_size: int = 256,
) -> dict:
    """Filter all-zero rows, recover PTB-XL folds, and cache float32 signals."""
    source_h5 = Path(source_h5)
    cache_dir = Path(cache_dir)
    ptbxl_cache_dir = Path(ptbxl_cache_dir)
    if not source_h5.is_file():
        raise FileNotFoundError(f"Missing image-to-signal H5: {source_h5}")
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = cache_dir / "metadata.json"

    if not force and metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if _cache_is_current(metadata, source_h5):
                return _load_cache(cache_dir, metadata)
        except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
            pass

    ptbxl = load_ptbxl_cache(ptbxl_cache_dir)
    diagnostic_labels = np.asarray(ptbxl["diagnostic_labels"], dtype=np.uint8)
    eligible_indices = np.flatnonzero(diagnostic_labels.sum(axis=1) > 0)

    with h5py.File(source_h5, "r") as handle:
        if set(handle.keys()) != {"labels", "signals"}:
            raise ValueError(
                f"Unexpected H5 keys: {sorted(handle.keys())}; "
                "expected labels and signals."
            )
        signal_dataset = handle["signals"]
        raw_labels = np.asarray(handle["labels"][:], dtype=np.float32)
        raw_count = len(signal_dataset)
        if signal_dataset.shape != (raw_count, N_FEATURES, N_STEPS):
            raise ValueError(
                f"Unexpected image-to-signal shape: {signal_dataset.shape}"
            )
        if raw_labels.shape != (raw_count, len(LABELS)):
            raise ValueError(
                f"Unexpected image-to-signal labels: {raw_labels.shape}"
            )
        if not np.isin(raw_labels, (0.0, 1.0)).all():
            raise ValueError("Image-to-signal labels are not binary.")
        if raw_count > len(eligible_indices):
            raise ValueError(
                "H5 contains more rows than eligible PTB-XL records."
            )

        raw_labels_uint8 = raw_labels.astype(np.uint8)
        raw_ptbxl_indices = eligible_indices[:raw_count]
        expected_labels = diagnostic_labels[raw_ptbxl_indices]
        if not np.array_equal(raw_labels_uint8, expected_labels):
            mismatch = int(
                np.flatnonzero(
                    np.any(raw_labels_uint8 != expected_labels, axis=1)
                )[0]
            )
            raise ValueError(
                "Cannot recover PTB-XL fold membership: H5 labels no longer "
                f"match eligible PTB-XL order at H5 row {mismatch}."
            )

        valid = np.zeros(raw_count, dtype=bool)
        contains_nonfinite = np.zeros(raw_count, dtype=bool)
        for start in range(0, raw_count, block_size):
            stop = min(start + block_size, raw_count)
            block = np.asarray(signal_dataset[start:stop])
            valid[start:stop] = ~np.all(block == 0, axis=(1, 2))
            contains_nonfinite[start:stop] = ~np.all(
                np.isfinite(block), axis=(1, 2)
            )

        h5_source_indices = np.flatnonzero(valid).astype(np.int64)
        valid_count = len(h5_source_indices)
        cached_signal_path = cache_dir / ARRAY_FILES["signals"]
        temporary_signal_path = cached_signal_path.with_suffix(
            cached_signal_path.suffix + ".building"
        )
        try:
            cached_signals = np.lib.format.open_memmap(
                temporary_signal_path,
                mode="w+",
                dtype=np.float32,
                shape=(valid_count, N_STEPS, N_FEATURES),
            )
            cursor = 0
            for start in range(0, raw_count, block_size):
                stop = min(start + block_size, raw_count)
                selected = valid[start:stop]
                selected_count = int(selected.sum())
                if selected_count == 0:
                    continue
                block = np.asarray(
                    signal_dataset[start:stop],
                    dtype=np.float32,
                )[selected]
                cached_signals[
                    cursor : cursor + selected_count
                ] = np.transpose(block, (0, 2, 1))
                cursor += selected_count
            cached_signals.flush()
            del cached_signals
            if cursor != valid_count:
                raise RuntimeError(
                    f"Cached {cursor} rows, expected {valid_count}."
                )
            os.replace(temporary_signal_path, cached_signal_path)
        finally:
            if temporary_signal_path.exists():
                temporary_signal_path.unlink()

    labels = raw_labels_uint8[valid]
    ptbxl_source_indices = raw_ptbxl_indices[valid].astype(np.int64)
    strat_folds = np.asarray(
        ptbxl["strat_folds"][ptbxl_source_indices],
        dtype=np.int8,
    )
    ecg_ids = np.asarray(
        ptbxl["ecg_ids"][ptbxl_source_indices],
        dtype=np.int64,
    )
    arrays_to_save = {
        "labels": labels,
        "h5_source_indices": h5_source_indices,
        "ptbxl_source_indices": ptbxl_source_indices,
        "strat_folds": strat_folds,
        "ecg_ids": ecg_ids,
    }
    for name, array in arrays_to_save.items():
        _atomic_save(cache_dir / ARRAY_FILES[name], array)

    stat = source_h5.stat()
    metadata = {
        "cache_version": CACHE_VERSION,
        "source_path": str(source_h5),
        "source_size_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "raw_signal_shape": [raw_count, N_FEATURES, N_STEPS],
        "raw_label_shape": [raw_count, len(LABELS)],
        "cached_signal_shape": [valid_count, N_STEPS, N_FEATURES],
        "valid_samples": valid_count,
        "excluded_all_zero_samples": int((~valid).sum()),
        "samples_with_nonfinite_values": int(contains_nonfinite.sum()),
        "label_order": list(LABELS),
        "positive_counts": {
            label: int(labels[:, index].sum())
            for index, label in enumerate(LABELS)
        },
        "fold_counts": {
            str(fold): int((strat_folds == fold).sum())
            for fold in range(1, 11)
        },
        "mapping_rule": (
            "H5 row i maps to the i-th PTB-XL record with at least one "
            "diagnostic sub-class label; exact equality of all 23 label "
            "columns was verified before recovering strat_fold."
        ),
        "preprocessing": (
            "Remove signals whose 12x1000 values are all zero; transpose "
            "12x1000 to 1000x12; normalize each retained ECG over all "
            "observed values in ECGDataset."
        ),
    }
    _atomic_write_json(metadata_path, metadata)
    return _load_cache(cache_dir, metadata)

