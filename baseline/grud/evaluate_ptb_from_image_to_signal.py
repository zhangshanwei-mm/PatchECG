#!/usr/bin/env python3
"""Evaluate one held-out PTB-XL fold after image-to-signal digitization."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from config import CACHE_DIR, FOLD_PAIRS, LABELS, RESULT_DIR, ensure_inside_root
from data_utils import ArrayDataset, load_cache
from evaluate import atomic_csv, atomic_json, atomic_npz, load_model, make_loader, predict_loader, resolve_device
from metrics import multilabel_metrics


from config import _ARCHIVE
SOURCE_H5 = _ARCHIVE / "ours/data/from_ours_pic_and_dig.h5"
OUTPUT_ROOT = RESULT_DIR / "ptb_from_image_to_signal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_digitized_test_fold(
    fold: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    if not SOURCE_H5.is_file():
        raise FileNotFoundError(f"Digitized PTB-XL file is missing: {SOURCE_H5}")

    _signals, cache_labels, _af_labels, strat_folds, ecg_ids = load_cache(CACHE_DIR)
    eligible_cache_indices = np.flatnonzero(np.asarray(cache_labels).sum(axis=1) > 0)

    with h5py.File(SOURCE_H5, "r") as handle:
        if set(handle.keys()) != {"labels", "signals"}:
            raise ValueError(f"Unexpected H5 keys: {list(handle.keys())}")
        h5_labels = np.asarray(handle["labels"], dtype=np.float32)
        signal_shape = tuple(handle["signals"].shape)
        if h5_labels.ndim != 2 or h5_labels.shape[1] != len(LABELS):
            raise ValueError(f"Expected labels [N, {len(LABELS)}], got {h5_labels.shape}")
        if signal_shape != (len(h5_labels), 12, 1000):
            raise ValueError(f"Expected signals [N, 12, 1000], got {signal_shape}")
        if len(h5_labels) > len(eligible_cache_indices):
            raise ValueError("H5 contains more samples than the labeled PTB-XL cache.")
        if not np.isfinite(h5_labels).all() or not np.all(
            (h5_labels == 0.0) | (h5_labels == 1.0)
        ):
            raise ValueError("H5 labels must be finite binary values.")

        # The H5 does not store ECG IDs. Its labels match, row for row, the prefix
        # of PTB-XL records having at least one diagnostic-subclass label. Refuse
        # to evaluate if that invariant ever stops holding.
        mapped_cache_indices = eligible_cache_indices[: len(h5_labels)]
        mapped_cache_labels = np.asarray(cache_labels[mapped_cache_indices], dtype=np.float32)
        if not np.array_equal(h5_labels, mapped_cache_labels):
            mismatch = np.flatnonzero(np.any(h5_labels != mapped_cache_labels, axis=1))
            raise ValueError(
                "Cannot safely map H5 rows to PTB-XL folds; label order mismatch at "
                f"row {int(mismatch[0]) if len(mismatch) else 'unknown'}."
            )

        test_strat_fold, validation_strat_fold = FOLD_PAIRS[fold]
        h5_positions = np.flatnonzero(
            np.asarray(strat_folds[mapped_cache_indices]) == test_strat_fold
        )
        if len(h5_positions) == 0:
            raise ValueError(f"No H5 samples found for test strat_fold={test_strat_fold}.")
        selected_cache_indices = mapped_cache_indices[h5_positions]
        selected_labels = h5_labels[h5_positions]
        selected_signals = np.asarray(
            handle["signals"][h5_positions], dtype=np.float32
        ).transpose(0, 2, 1)

    nonfinite_before = ~np.isfinite(selected_signals)
    zero_before = selected_signals == 0.0
    all_zero_leads = np.all(zero_before, axis=1)
    all_zero_samples = np.all(zero_before, axis=(1, 2))

    # The digitizer encodes non-rendered time ranges and failed leads with exact
    # zeros. GRU-D requires missing observations as NaN so that masks and deltas
    # are constructed correctly. Exact zeros are therefore converted in memory;
    # the source H5 remains untouched.
    selected_signals[nonfinite_before | zero_before] = np.nan
    observed_fraction = np.isfinite(selected_signals).mean(axis=(1, 2)).astype(np.float32)

    quality = {
        "source_h5_samples": int(len(h5_labels)),
        "mapped_ptbxl_cache_prefix_samples": int(len(mapped_cache_indices)),
        "test_strat_fold": int(test_strat_fold),
        "validation_strat_fold": int(validation_strat_fold),
        "evaluated_samples": int(len(h5_positions)),
        "nonfinite_values_before_conversion": int(nonfinite_before.sum()),
        "zero_values_converted_to_missing": int(zero_before.sum()),
        "all_zero_leads": int(all_zero_leads.sum()),
        "all_zero_samples": int(all_zero_samples.sum()),
        "observed_fraction_mean": float(observed_fraction.mean()),
        "observed_fraction_std": float(observed_fraction.std(ddof=0)),
        "observed_fraction_min": float(observed_fraction.min()),
        "observed_fraction_max": float(observed_fraction.max()),
    }
    return (
        selected_signals,
        selected_labels,
        h5_positions.astype(np.int64),
        selected_cache_indices.astype(np.int64),
        np.asarray(ecg_ids[selected_cache_indices]),
        {"quality": quality, "observed_fraction": observed_fraction},
    )


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Batch size must be positive and workers non-negative.")

    output_dir = ensure_inside_root(OUTPUT_ROOT / f"fold{args.fold}")
    output_paths = (
        output_dir / "metrics.json",
        output_dir / "per_class.csv",
        output_dir / "predictions.npz",
    )
    existing = [str(path) for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing results; pass --overwrite if intended: "
            + ", ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    (
        signals,
        labels,
        h5_indices,
        cache_indices,
        ecg_ids,
        data_info,
    ) = load_digitized_test_fold(args.fold)
    dataset = ArrayDataset(signals, labels)
    loader = make_loader(dataset, args.batch_size, args.num_workers, device, 12000 + args.fold)
    model, checkpoint, checkpoint_path = load_model("subclasses", args.fold, device)
    true_labels, scores, positions = predict_loader(
        model, loader, device, "subclasses"
    )
    thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float64)
    summary, per_class = multilabel_metrics(true_labels, scores, thresholds, LABELS)

    selected_h5_indices = h5_indices[positions]
    selected_cache_indices = cache_indices[positions]
    selected_ecg_ids = ecg_ids[positions]
    observed_fraction = data_info["observed_fraction"][positions]
    elapsed_seconds = time.time() - start_time

    payload = {
        "task": "subclasses",
        "dataset": "PTB-XL image-to-signal digitization",
        "source_h5": str(SOURCE_H5),
        "fold": int(args.fold),
        "checkpoint": str(checkpoint_path),
        "checkpoint_best_epoch": int(checkpoint["best_epoch"]),
        "label_order": list(LABELS),
        "mapping": (
            "H5 rows equal the prefix of PTB-XL records with at least one "
            "diagnostic-subclass label; the equality is asserted before evaluation."
        ),
        "preprocessing": (
            "Transpose [12,1000] to [1000,12], convert exact-zero digitizer "
            "padding/failures to NaN, then apply the training-time observed-only "
            "per-record z-score normalization."
        ),
        "threshold_source": "Saved validation-fold thresholds; no test-set recalibration.",
        "data_quality": data_info["quality"],
        "metrics": summary,
        "elapsed_seconds": elapsed_seconds,
    }
    atomic_json(output_dir / "metrics.json", payload)
    atomic_csv(output_dir / "per_class.csv", per_class)
    atomic_npz(
        output_dir / "predictions.npz",
        h5_indices=selected_h5_indices,
        cache_indices=selected_cache_indices,
        ecg_ids=selected_ecg_ids,
        strat_fold=np.full(len(positions), FOLD_PAIRS[args.fold][0], dtype=np.int8),
        experiment_fold=np.full(len(positions), args.fold, dtype=np.int8),
        labels=true_labels.astype(np.float32),
        scores=scores.astype(np.float32),
        thresholds=thresholds,
        observed_fraction=observed_fraction,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
