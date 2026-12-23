#!/usr/bin/env python3
"""Train one GRU-D task/fold using the PatchECG five-fold protocol."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pypots
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    CACHE_DIR,
    FOLD_PAIRS,
    LABELS,
    MODEL_DIR,
    N_FEATURES,
    N_STEPS,
    RESULT_DIR,
    create_output_directories,
    ensure_inside_root,
)
from data_utils import (
    PTBXLDataset,
    apply_layouts,
    estimate_empirical_mean,
    fixed_random_layout_ids,
    layout_observation_masks,
    load_cache,
    normalize_observed,
    random_segment_mask,
    seed_everything,
    seed_worker,
    split_indices,
)
from metrics import binary_metrics, find_optimal_thresholds, multilabel_metrics
from model import GRUDClassifier, MultiLabelFocalLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("subclasses", "af"))
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Defaults to 1e-3 for subclasses and 1e-4 for AF.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--scheduler-patience", type=int, default=3)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--subclass-loss", choices=("focal", "bce"), default="focal"
    )
    parser.add_argument(
        "--af-pos-weight",
        default="auto",
        help="Use 'auto', 'none', or a positive numeric value.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested but unavailable.")
    return device


def make_loader(
    dataset: PTBXLDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def parse_af_pos_weight(
    value: str,
    training_labels: np.ndarray,
    device: torch.device,
) -> Optional[torch.Tensor]:
    normalized = str(value).strip().lower()
    if normalized == "none":
        return None
    if normalized == "auto":
        positives = float(np.asarray(training_labels).sum())
        negatives = float(len(training_labels) - positives)
        if positives <= 0:
            raise ValueError("AF training split has no positive samples.")
        numeric = negatives / positives
    else:
        numeric = float(value)
        if numeric <= 0:
            raise ValueError("AF positive weight must be positive.")
    return torch.tensor([numeric], dtype=torch.float32, device=device)


@torch.no_grad()
def predict(
    model: GRUDClassifier,
    loader: DataLoader,
    layout_by_source_index: np.ndarray,
    layout_masks: torch.Tensor,
    device: torch.device,
    task: str,
    max_batches: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    collected_labels: List[np.ndarray] = []
    collected_scores: List[np.ndarray] = []
    collected_indices: List[np.ndarray] = []
    for batch_index, (signals, labels, source_indices) in enumerate(loader):
        signals = signals.to(device, non_blocking=True)
        layout_ids = torch.from_numpy(
            np.asarray(
                layout_by_source_index[source_indices.numpy()], dtype=np.int64
            )
        ).to(device)
        signals = apply_layouts(signals, layout_ids, masks=layout_masks)
        signals = normalize_observed(signals)
        logits = model(signals)
        scores = torch.sigmoid(logits)
        if task == "af":
            scores = scores[:, 0]
        collected_labels.append(labels.numpy())
        collected_scores.append(scores.float().cpu().numpy())
        collected_indices.append(source_indices.numpy())
        if max_batches and batch_index + 1 >= max_batches:
            break
    return (
        np.concatenate(collected_labels),
        np.concatenate(collected_scores),
        np.concatenate(collected_indices),
    )


def copy_state_to_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def atomic_json_dump(path: Path, payload: Dict) -> None:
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


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.hidden_size <= 0:
        raise ValueError("Epochs, batch size, and hidden size must be positive.")
    if args.num_workers < 0 or args.max_train_batches < 0:
        raise ValueError("Worker and batch limits cannot be negative.")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("Dropout must be in [0, 1).")
    create_output_directories()

    task_seed = args.seed + args.fold + (1000 if args.task == "af" else 0)
    seed_everything(task_seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    task_directory = "AF" if args.task == "af" else "subclasses"
    checkpoint_path = MODEL_DIR / task_directory / f"grud_fold{args.fold}.pt"
    ensure_inside_root(checkpoint_path)
    if checkpoint_path.exists() and not args.overwrite and not args.smoke_test:
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}. Use --overwrite to replace it."
        )

    signals, subclass_labels, af_labels, strat_folds, _ecg_ids = load_cache(CACHE_DIR)
    labels = subclass_labels if args.task == "subclasses" else af_labels
    train_indices, validation_indices, test_indices = split_indices(
        args.task, args.fold, subclass_labels, strat_folds
    )
    training_labels = np.asarray(labels[train_indices])

    train_dataset = PTBXLDataset(signals, labels, train_indices)
    validation_dataset = PTBXLDataset(signals, labels, validation_indices)
    test_dataset = PTBXLDataset(signals, labels, test_indices)
    train_loader = make_loader(
        train_dataset,
        args.batch_size,
        True,
        args.num_workers,
        task_seed,
        device,
    )
    mean_loader = make_loader(
        train_dataset,
        args.batch_size,
        False,
        args.num_workers,
        task_seed + 1,
        device,
    )
    validation_loader = make_loader(
        validation_dataset,
        args.batch_size,
        False,
        args.num_workers,
        task_seed + 2,
        device,
    )
    test_loader = make_loader(
        test_dataset,
        args.batch_size,
        False,
        args.num_workers,
        task_seed + 3,
        device,
    )

    validation_layouts_local = fixed_random_layout_ids(
        len(validation_indices), task_seed + 101
    )
    test_layouts_local = fixed_random_layout_ids(len(test_indices), task_seed + 202)
    validation_layout_by_source = np.full(len(signals), -1, dtype=np.int64)
    validation_layout_by_source[validation_indices] = validation_layouts_local
    test_layout_by_source = np.full(len(signals), -1, dtype=np.int64)
    test_layout_by_source[test_indices] = test_layouts_local
    layout_masks = torch.from_numpy(layout_observation_masks()).to(device)

    n_outputs = len(LABELS) if args.task == "subclasses" else 1
    model = GRUDClassifier(
        n_steps=N_STEPS,
        n_features=N_FEATURES,
        hidden_size=args.hidden_size,
        n_outputs=n_outputs,
        dropout=args.dropout,
    ).to(device)
    empirical_mean = estimate_empirical_mean(
        mean_loader,
        device,
        max_batches=1 if args.smoke_test else 0,
    )
    model.set_empirical_mean(empirical_mean)

    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 1e-3 if args.task == "subclasses" else 1e-4
    if args.task == "subclasses":
        criterion: nn.Module
        criterion = (
            MultiLabelFocalLoss()
            if args.subclass_loss == "focal"
            else nn.BCEWithLogitsLoss()
        )
        af_pos_weight_value = None
    else:
        af_pos_weight = parse_af_pos_weight(
            args.af_pos_weight, training_labels, device
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=af_pos_weight)
        af_pos_weight_value = (
            None if af_pos_weight is None else float(af_pos_weight.item())
        )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=args.scheduler_patience,
        min_lr=1e-6,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    mask_generator = torch.Generator(device=device)
    mask_generator.manual_seed(task_seed + 303)

    model_parameters = sum(parameter.numel() for parameter in model.parameters())
    test_strat_fold, validation_strat_fold = FOLD_PAIRS[args.fold]
    configuration = {
        "task": args.task,
        "fold": args.fold,
        "test_strat_fold": test_strat_fold,
        "validation_strat_fold": validation_strat_fold,
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "test_samples": int(len(test_indices)),
        "n_steps": N_STEPS,
        "n_features": N_FEATURES,
        "n_outputs": n_outputs,
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "model_parameters": model_parameters,
        "epochs_requested": 1 if args.smoke_test else args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "scheduler_patience": args.scheduler_patience,
        "gradient_clip": args.gradient_clip,
        "subclass_loss": args.subclass_loss if args.task == "subclasses" else None,
        "af_pos_weight": af_pos_weight_value,
        "training_missingness": "one contiguous 0%-80% segment per lead per batch",
        "validation_layout": "fixed random draw from layouts 0-5",
        "test_layout": "fixed random draw from layouts 0-5",
        "normalization": "per-record observed-value z-score; NaNs retained",
        "seed": task_seed,
        "device": str(device),
        "amp": amp_enabled,
        "torch_version": torch.__version__,
        "pypots_version": pypots.__version__,
    }
    print(json.dumps(configuration, ensure_ascii=False, indent=2), flush=True)
    print(f"empirical_mean={empirical_mean.cpu().tolist()}", flush=True)

    best_metric = -math.inf
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    epochs_without_improvement = 0
    epochs_to_run = 1 if args.smoke_test else args.epochs
    max_train_batches = 1 if args.smoke_test else args.max_train_batches
    total_start = time.time()

    for epoch in range(1, epochs_to_run + 1):
        epoch_start = time.time()
        model.train()
        losses: List[float] = []
        for batch_index, (batch_signals, batch_labels, _indices) in enumerate(
            train_loader
        ):
            batch_signals = batch_signals.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True).float()
            batch_signals = random_segment_mask(batch_signals, mask_generator)
            batch_signals = normalize_observed(batch_signals)
            if args.task == "af":
                batch_labels = batch_labels.reshape(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(batch_signals)
                loss = criterion(logits.float(), batch_labels)
            scaler.scale(loss).backward()
            if args.gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            if max_train_batches and batch_index + 1 >= max_train_batches:
                break
        if not losses:
            raise RuntimeError("Training DataLoader produced no batches.")

        validation_labels, validation_scores, _ = predict(
            model,
            validation_loader,
            validation_layout_by_source,
            layout_masks,
            device,
            args.task,
            max_batches=1 if args.smoke_test else 0,
        )
        if args.smoke_test:
            print(
                "SMOKE_TEST_OK "
                f"task={args.task} fold={args.fold} "
                f"loss={np.mean(losses):.8f} "
                f"validation_labels={validation_labels.shape} "
                f"validation_scores={validation_scores.shape}",
                flush=True,
            )
            return

        if args.task == "subclasses":
            validation_summary, _ = multilabel_metrics(
                validation_labels,
                validation_scores,
                np.full(len(LABELS), 0.5),
                LABELS,
            )
            validation_metric = float(validation_summary["macro_auroc"])
        else:
            validation_summary = binary_metrics(
                validation_labels, validation_scores, threshold=0.5
            )
            validation_metric = float(validation_summary["auroc"])
        scheduler.step(validation_metric)
        current_lr = float(optimizer.param_groups[0]["lr"])
        improved = math.isfinite(validation_metric) and validation_metric > best_metric
        if improved:
            best_metric = validation_metric
            best_epoch = epoch
            best_state = copy_state_to_cpu(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epoch_record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_selection_metric": validation_metric,
            "learning_rate": current_lr,
            "seconds": time.time() - epoch_start,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record), flush=True)
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(
                f"early_stopping epoch={epoch} best_epoch={best_epoch} "
                f"best_metric={best_metric:.6f}",
                flush=True,
            )
            break

    if best_state is None:
        raise RuntimeError("No finite validation metric was observed.")
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    validation_labels, validation_scores, validation_source_indices = predict(
        model,
        validation_loader,
        validation_layout_by_source,
        layout_masks,
        device,
        args.task,
    )
    test_labels, test_scores, test_source_indices = predict(
        model,
        test_loader,
        test_layout_by_source,
        layout_masks,
        device,
        args.task,
    )
    thresholds = find_optimal_thresholds(validation_labels, validation_scores)
    if args.task == "subclasses":
        validation_summary, validation_per_class = multilabel_metrics(
            validation_labels, validation_scores, thresholds, LABELS
        )
        test_summary, test_per_class = multilabel_metrics(
            test_labels, test_scores, thresholds, LABELS
        )
        validation_per_class_payload = validation_per_class.to_dict(orient="records")
        test_per_class_payload = test_per_class.to_dict(orient="records")
    else:
        validation_summary = binary_metrics(
            validation_labels, validation_scores, float(thresholds[0])
        )
        test_summary = binary_metrics(
            test_labels, test_scores, float(thresholds[0])
        )
        validation_per_class_payload = []
        test_per_class_payload = []

    checkpoint = {
        "state_dict": best_state,
        "task": args.task,
        "fold": args.fold,
        "model_config": {
            "n_steps": N_STEPS,
            "n_features": N_FEATURES,
            "hidden_size": args.hidden_size,
            "n_outputs": n_outputs,
            "dropout": args.dropout,
        },
        "training_config": configuration,
        "best_epoch": best_epoch,
        "best_validation_selection_metric": best_metric,
        "thresholds": thresholds.tolist(),
        "validation_summary": validation_summary,
        "test_random_layout_summary": test_summary,
        "validation_per_class": validation_per_class_payload,
        "test_random_layout_per_class": test_per_class_payload,
        "history": history,
        "validation_source_indices": validation_source_indices,
        "test_source_indices": test_source_indices,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_checkpoint = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    try:
        torch.save(checkpoint, temporary_checkpoint)
        os.replace(temporary_checkpoint, checkpoint_path)
    finally:
        temporary_checkpoint.unlink(missing_ok=True)

    result_directory = (
        RESULT_DIR / "AF" if args.task == "af" else RESULT_DIR / "7layout"
    )
    training_result_path = result_directory / f"fold{args.fold}" / "training.json"
    result_payload = {
        "configuration": configuration,
        "best_epoch": best_epoch,
        "best_validation_selection_metric": best_metric,
        "thresholds": thresholds.tolist(),
        "validation_summary": validation_summary,
        "test_random_layout_summary": test_summary,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "elapsed_seconds": time.time() - total_start,
    }
    atomic_json_dump(training_result_path, result_payload)
    print(f"best_epoch={best_epoch}", flush=True)
    print(f"best_validation_metric={best_metric:.6f}", flush=True)
    print(json.dumps({"test": test_summary}), flush=True)
    print(f"checkpoint={checkpoint_path}", flush=True)
    print(f"training_result={training_result_path}", flush=True)
    print(f"training_seconds={time.time() - total_start:.2f}", flush=True)


if __name__ == "__main__":
    main()
