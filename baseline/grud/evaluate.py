#!/usr/bin/env python3
"""Evaluate one fold on seven layouts, AF, Chaoyang, and PM data."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import (
    CACHE_DIR,
    LABELS,
    LAYOUT_NAMES,
    MODEL_DIR,
    RESULT_DIR,
    create_output_directories,
    ensure_inside_root,
)
from data_utils import (
    ArrayDataset,
    PTBXLDataset,
    apply_layouts,
    fixed_random_layout_ids,
    layout_observation_masks,
    load_cache,
    normalize_observed,
    seed_worker,
    split_indices,
)
from external_data import load_chaoyang, load_pm_dataset
from metrics import binary_metrics, multilabel_metrics
from model import GRUDClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("layouts", "af", "chaoyang", "pm"),
        default=("layouts", "af", "chaoyang", "pm"),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested but unavailable.")
    return device


def make_loader(
    dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def load_model(
    task: str,
    fold: int,
    device: torch.device,
) -> Tuple[GRUDClassifier, Dict, Path]:
    task_directory = "AF" if task == "af" else "subclasses"
    checkpoint_path = MODEL_DIR / task_directory / f"grud_fold{fold}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("task") != task or int(checkpoint.get("fold", -1)) != fold:
        raise ValueError(f"Checkpoint metadata mismatch: {checkpoint_path}")
    model = GRUDClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    return model, checkpoint, checkpoint_path


@torch.no_grad()
def predict_loader(
    model: GRUDClassifier,
    loader: DataLoader,
    device: torch.device,
    task: str,
    layout_by_source_index: Optional[np.ndarray] = None,
    layout_masks: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels_out: List[np.ndarray] = []
    scores_out: List[np.ndarray] = []
    indices_out: List[np.ndarray] = []
    for signals, labels, source_indices in loader:
        signals = signals.to(device, non_blocking=True)
        if layout_by_source_index is not None:
            if layout_masks is None:
                raise ValueError("Layout masks are required with layout assignments.")
            layout_ids = torch.from_numpy(
                np.asarray(
                    layout_by_source_index[source_indices.numpy()], dtype=np.int64
                )
            ).to(device)
            signals = apply_layouts(signals, layout_ids, masks=layout_masks)
        signals = normalize_observed(signals)
        scores = torch.sigmoid(model(signals))
        if task == "af":
            scores = scores[:, 0]
        labels_out.append(labels.numpy())
        scores_out.append(scores.float().cpu().numpy())
        indices_out.append(source_indices.numpy())
    return (
        np.concatenate(labels_out),
        np.concatenate(scores_out),
        np.concatenate(indices_out),
    )


def atomic_json(path: Path, payload: Dict) -> None:
    ensure_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    ensure_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        frame.to_csv(temporary, index=False, float_format="%.8f")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_npz(path: Path, **arrays) -> None:
    ensure_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def safe_layout_directory(layout_id: int) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", LAYOUT_NAMES[layout_id]).strip("_")
    return f"layout{layout_id}_{name}"


def evaluate_internal_layouts(
    task: str,
    fold: int,
    model: GRUDClassifier,
    checkpoint: Dict,
    signals: np.ndarray,
    subclass_labels: np.ndarray,
    af_labels: np.ndarray,
    strat_folds: np.ndarray,
    ecg_ids: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> None:
    labels = subclass_labels if task == "subclasses" else af_labels
    _train, _validation, test_indices = split_indices(
        task, fold, subclass_labels, strat_folds
    )
    dataset = PTBXLDataset(signals, labels, test_indices)
    loader = make_loader(dataset, batch_size, num_workers, device, 7000 + fold)
    masks = torch.from_numpy(layout_observation_masks()).to(device)
    thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float64)
    result_root = RESULT_DIR / ("7layout" if task == "subclasses" else "AF")
    for layout_id in range(7):
        assignments = np.full(len(signals), -1, dtype=np.int64)
        if layout_id < 6:
            assignments[test_indices] = layout_id
        else:
            task_seed = int(checkpoint["training_config"]["seed"])
            assignments[test_indices] = fixed_random_layout_ids(
                len(test_indices), task_seed + 202
            )
        true_labels, scores, source_indices = predict_loader(
            model,
            loader,
            device,
            task,
            layout_by_source_index=assignments,
            layout_masks=masks,
        )
        output_dir = result_root / safe_layout_directory(layout_id) / f"fold{fold}"
        if task == "subclasses":
            summary, per_class = multilabel_metrics(
                true_labels, scores, thresholds, LABELS
            )
            atomic_csv(output_dir / "per_class.csv", per_class)
        else:
            summary = binary_metrics(true_labels, scores, float(thresholds[0]))
        payload = {
            "task": task,
            "fold": fold,
            "layout_id": layout_id,
            "layout": LAYOUT_NAMES[layout_id],
            "checkpoint": str(
                MODEL_DIR
                / ("AF" if task == "af" else "subclasses")
                / f"grud_fold{fold}.pt"
            ),
            "metrics": summary,
        }
        atomic_json(output_dir / "metrics.json", payload)
        atomic_npz(
            output_dir / "predictions.npz",
            source_indices=source_indices.astype(np.int64),
            ecg_ids=np.asarray(ecg_ids[source_indices]),
            labels=true_labels,
            scores=scores,
            thresholds=thresholds,
        )
        selection_metric = summary.get("macro_auroc", summary.get("auroc"))
        print(
            f"task={task} fold={fold} layout={LAYOUT_NAMES[layout_id]} "
            f"auroc={selection_metric:.6f}",
            flush=True,
        )


def evaluate_chaoyang(
    fold: int,
    model: GRUDClassifier,
    checkpoint: Dict,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> None:
    signals, labels, sources = load_chaoyang()
    dataset = ArrayDataset(signals, labels)
    loader = make_loader(dataset, batch_size, num_workers, device, 8000 + fold)
    true_labels, scores, sample_indices = predict_loader(
        model, loader, device, "af"
    )
    threshold = float(checkpoint["thresholds"][0])
    summary = binary_metrics(true_labels, scores, threshold)
    output_dir = RESULT_DIR / "chaoyang" / f"fold{fold}"
    atomic_json(
        output_dir / "metrics.json",
        {
            "task": "af",
            "fold": fold,
            "dataset": "Chaoyang",
            "input_files_unchanged": True,
            "metrics": summary,
        },
    )
    atomic_npz(
        output_dir / "predictions.npz",
        sample_indices=sample_indices,
        source=sources[sample_indices],
        labels=true_labels,
        scores=scores,
        threshold=np.asarray([threshold]),
    )
    print(f"chaoyang fold={fold} auroc={summary['auroc']:.6f}", flush=True)


def evaluate_pm(
    fold: int,
    model: GRUDClassifier,
    checkpoint: Dict,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> None:
    records, signals, labels = load_pm_dataset()
    dataset = ArrayDataset(signals, labels)
    loader = make_loader(dataset, batch_size, num_workers, device, 9000 + fold)
    true_labels, scores, sample_indices = predict_loader(
        model, loader, device, "subclasses"
    )
    thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float64)
    summary, per_class = multilabel_metrics(
        true_labels, scores, thresholds, LABELS
    )
    if int(summary["n_auroc_outputs"]) != 20:
        raise ValueError(
            f"PM evaluation should have 20 AUROC-compatible labels, got "
            f"{summary['n_auroc_outputs']}"
        )
    output_dir = RESULT_DIR / "PM" / f"fold{fold}"
    atomic_json(
        output_dir / "metrics.json",
        {
            "task": "subclasses",
            "fold": fold,
            "dataset": "PM-ECG-ID",
            "signal_samples": 700,
            "source_ecgs": 100,
            "metrics": summary,
        },
    )
    atomic_csv(output_dir / "per_class.csv", per_class)
    selected_records = records.iloc[sample_indices]
    atomic_npz(
        output_dir / "predictions.npz",
        sample_indices=sample_indices,
        signal_key=selected_records["signal_key"].astype(str).to_numpy(),
        ptb_ecg_id=selected_records["ptb_ecg_id"].to_numpy(),
        ecg_format=selected_records["ecg_format"].astype(str).to_numpy(),
        labels=true_labels,
        scores=scores,
        thresholds=thresholds,
    )
    print(f"PM fold={fold} macro_auroc={summary['macro_auroc']:.6f}", flush=True)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Batch size must be positive and workers non-negative.")
    create_output_directories()
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    signals, subclass_labels, af_labels, strat_folds, ecg_ids = load_cache(CACHE_DIR)

    subclass_model = subclass_checkpoint = None
    af_model = af_checkpoint = None
    if any(mode in args.modes for mode in ("layouts", "pm")):
        subclass_model, subclass_checkpoint, _ = load_model(
            "subclasses", args.fold, device
        )
    if any(mode in args.modes for mode in ("af", "chaoyang")):
        af_model, af_checkpoint, _ = load_model("af", args.fold, device)

    if "layouts" in args.modes:
        assert subclass_model is not None and subclass_checkpoint is not None
        evaluate_internal_layouts(
            "subclasses",
            args.fold,
            subclass_model,
            subclass_checkpoint,
            signals,
            subclass_labels,
            af_labels,
            strat_folds,
            ecg_ids,
            device,
            args.batch_size,
            args.num_workers,
        )
    if "af" in args.modes:
        assert af_model is not None and af_checkpoint is not None
        evaluate_internal_layouts(
            "af",
            args.fold,
            af_model,
            af_checkpoint,
            signals,
            subclass_labels,
            af_labels,
            strat_folds,
            ecg_ids,
            device,
            args.batch_size,
            args.num_workers,
        )
    if "chaoyang" in args.modes:
        assert af_model is not None and af_checkpoint is not None
        evaluate_chaoyang(
            args.fold,
            af_model,
            af_checkpoint,
            device,
            args.batch_size,
            args.num_workers,
        )
    if "pm" in args.modes:
        assert subclass_model is not None and subclass_checkpoint is not None
        evaluate_pm(
            args.fold,
            subclass_model,
            subclass_checkpoint,
            device,
            args.batch_size,
            args.num_workers,
        )
    print(f"EVALUATION_COMPLETE fold={args.fold} modes={args.modes}", flush=True)


if __name__ == "__main__":
    main()
