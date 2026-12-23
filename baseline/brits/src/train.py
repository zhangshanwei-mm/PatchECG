#!/usr/bin/env python3
"""Train one BRITS fold for diagnostic subclasses or AF."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pypots
import torch
from torch.utils.data import DataLoader

from constants import _paths
from constants import (
    CACHE_DIR, DEFAULT_SEED, LABELS, LOG_DIR, MODEL_DIR,
    N_FEATURES, N_STEPS, RESULT_DIR,
)
from data import (
    ECGDataset, load_ptbxl_cache, make_layout_ids,
    seed_everything, split_indices,
)
from metrics import (
    atomic_write_json, binary_metrics, find_balanced_accuracy_thresholds,
    multilabel_metrics,
)
from model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("multilabel", "af"), required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--cache-dir", type=Path, default=_paths.CACHE)
    parser.add_argument("--model-root", type=Path, default=MODEL_DIR)
    parser.add_argument("--result-root", type=Path, default=RESULT_DIR)
    parser.add_argument("--log-root", type=Path, default=LOG_DIR)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--rnn-hidden-size", type=int, default=64)
    parser.add_argument("--classification-weight", type=float, default=1.0)
    parser.add_argument("--reconstruction-weight", type=float, default=0.1)
    parser.add_argument("--pos-weight-cap", type=float, default=20.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {value}")
    return device


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def move_inputs(batch: dict, device: torch.device) -> dict:
    return {
        direction: {
            key: value.to(device, non_blocking=True)
            for key, value in batch[direction].items()
        }
        for direction in ("forward", "backward")
    }


def build_loader(
    dataset: ECGDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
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
        generator=generator,
    )


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels, scores, source_indices = [], [], []
    for batch in loader:
        result = model(move_inputs(batch, device))
        labels.append(batch["y"].numpy())
        scores.append(result["probabilities"].float().cpu().numpy())
        source_indices.append(batch["source_index"].numpy())
    return (
        np.concatenate(labels),
        np.concatenate(scores),
        np.concatenate(source_indices),
    )


def compute_pos_weight(
    labels: np.ndarray,
    train_indices: np.ndarray,
    cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = np.asarray(labels[train_indices], dtype=np.float64)
    if selected.ndim == 1:
        selected = selected[:, None]
    positives = selected.sum(axis=0)
    negatives = len(selected) - positives
    if np.any(positives == 0):
        raise ValueError(
            f"Training outputs without positives: {np.flatnonzero(positives == 0)}"
        )
    weights = np.clip(negatives / positives, 1.0, cap).astype(np.float32)
    return weights, positives.astype(np.int64), negatives.astype(np.int64)


def selection_and_metrics(
    task: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> tuple[np.ndarray, dict, float]:
    if thresholds is None:
        thresholds = find_balanced_accuracy_thresholds(y_true, y_score)
    if task == "multilabel":
        result = multilabel_metrics(y_true, y_score, thresholds, LABELS)
        selection = float(result["macro_auroc"])
    else:
        result = binary_metrics(y_true, y_score, float(thresholds[0]))
        selection = float(result["auroc"])
    return thresholds, result, selection


def checkpoint_is_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return bool(torch.load(path, map_location="cpu").get("complete", False))
    except Exception:
        return False


def output_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    task_directory = "multilabel" if args.task == "multilabel" else "AF"
    if args.run_name:
        model_directory = (
            args.model_root / "tuning" / args.run_name / args.task / f"fold{args.fold}"
        )
        result_directory = args.result_root / "tuning" / args.run_name / args.task
        history_path = (
            args.log_root / "tuning" / args.run_name
            / f"{args.task}_fold{args.fold}_history.json"
        )
    else:
        model_directory = args.model_root / task_directory / f"fold{args.fold}"
        result_directory = (
            args.result_root / "7layout"
            if args.task == "multilabel"
            else args.result_root / "AF"
        )
        history_path = args.log_root / f"{args.task}_fold{args.fold}_history.json"
    return model_directory, result_directory, history_path


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience < 1:
        raise ValueError("epochs, batch size, and patience must be positive.")
    if args.max_train_batches < 0:
        raise ValueError("max-train-batches cannot be negative.")

    model_directory, result_directory, history_path = output_paths(args)
    checkpoint_path = model_directory / "best.pt"
    if not args.force and checkpoint_is_complete(checkpoint_path):
        print(f"SKIP_COMPLETE_CHECKPOINT {checkpoint_path}")
        return

    device = resolve_device(args.device)
    effective_seed = int(args.seed + args.fold * 10_000)
    seed_everything(effective_seed)
    arrays = load_ptbxl_cache(args.cache_dir)
    signals = arrays["signals"]
    strat_folds = np.asarray(arrays["strat_folds"])
    if args.task == "multilabel":
        labels = arrays["diagnostic_labels"]
        eligible = np.asarray(labels).sum(axis=1) > 0
        n_outputs = len(LABELS)
    else:
        labels = arrays["af_labels"]
        eligible = np.ones(len(labels), dtype=bool)
        n_outputs = 1

    split = split_indices(strat_folds, args.fold, eligible)
    train_indices = split["train"]
    validation_indices = split["validation"]
    test_indices = split["test"]
    validation_layouts = make_layout_ids(
        len(validation_indices), 6, effective_seed + 101
    )
    test_layouts = make_layout_ids(len(test_indices), 6, effective_seed + 202)

    train_dataset = ECGDataset(
        signals, labels, train_indices, mode="train", seed=effective_seed + 303
    )
    validation_dataset = ECGDataset(
        signals, labels, validation_indices, mode="fixed",
        layout_ids=validation_layouts, seed=effective_seed + 404,
    )
    test_dataset = ECGDataset(
        signals, labels, test_indices, mode="fixed",
        layout_ids=test_layouts, seed=effective_seed + 505,
    )
    train_loader = build_loader(
        train_dataset, args.batch_size, True, effective_seed + 606,
        args.num_workers, device,
    )
    validation_loader = build_loader(
        validation_dataset, args.batch_size, False, effective_seed + 707,
        args.num_workers, device,
    )
    test_loader = build_loader(
        test_dataset, args.batch_size, False, effective_seed + 808,
        args.num_workers, device,
    )

    pos_weight, positives, negatives = compute_pos_weight(
        labels, train_indices, args.pos_weight_cap
    )
    model_config = {
        "n_steps": N_STEPS,
        "n_features": N_FEATURES,
        "n_outputs": n_outputs,
        "rnn_hidden_size": args.rnn_hidden_size,
        "classification_weight": args.classification_weight,
        "reconstruction_weight": args.reconstruction_weight,
    }
    model = build_model(
        model_config, pos_weight=torch.from_numpy(pos_weight)
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5,
        patience=max(1, args.patience // 2), min_lr=1e-6,
    )
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    configuration = {
        "task": args.task,
        "fold": args.fold,
        "validation_strat_fold": split["validation_fold"],
        "test_strat_fold": split["test_fold"],
        "train_strat_folds": [
            value for value in range(1, 11)
            if value not in (split["validation_fold"], split["test_fold"])
        ],
        "seed": int(args.seed),
        "effective_seed": effective_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "rnn_hidden_size": args.rnn_hidden_size,
        "classification_weight": args.classification_weight,
        "reconstruction_weight": args.reconstruction_weight,
        "pos_weight_cap": args.pos_weight_cap,
        "patience": args.patience,
        "num_workers": args.num_workers,
        "amp": amp_enabled,
        "grad_clip": args.grad_clip,
        "max_train_batches": args.max_train_batches,
        "run_name": args.run_name,
        "device": str(device),
        "pypots_version": getattr(pypots, "__version__", "unknown"),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "model": model_config,
        "sample_counts": {
            "train": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "training_positive_counts": positives.tolist(),
        "training_negative_counts": negatives.tolist(),
        "pos_weight": pos_weight.tolist(),
        "validation_layout_counts": {
            str(layout): int((validation_layouts == layout).sum())
            for layout in range(6)
        },
        "test_layout_counts": {
            str(layout): int((test_layouts == layout).sum())
            for layout in range(6)
        },
    }
    model_directory.mkdir(parents=True, exist_ok=True)
    result_directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(model_directory / "config.json", configuration)

    history, best_metric, best_epoch = [], -np.inf, 0
    epochs_without_improvement = 0
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_dataset.set_epoch(epoch)
        model.train()
        running = {
            key: 0.0 for key in (
                "loss", "classification_loss",
                "reconstruction_loss", "consistency_loss"
            )
        }
        running["samples"] = 0
        for batch_index, batch in enumerate(train_loader, start=1):
            if args.max_train_batches and batch_index > args.max_train_batches:
                break
            targets = batch["y"].to(device, non_blocking=True)
            inputs = move_inputs(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp_enabled
            ):
                output = model(inputs, targets)
                loss = output["loss"]
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            current_batch_size = int(targets.shape[0])
            running["samples"] += current_batch_size
            for key in (
                "loss", "classification_loss",
                "reconstruction_loss", "consistency_loss"
            ):
                running[key] += float(output[key].detach().cpu()) * current_batch_size

        if running["samples"] == 0:
            raise RuntimeError("No training batches were processed.")
        train_metrics = {
            key: running[key] / running["samples"]
            for key in (
                "loss", "classification_loss",
                "reconstruction_loss", "consistency_loss"
            )
        }
        validation_true, validation_score, _ = predict(
            model, validation_loader, device
        )
        thresholds, validation_metrics, selection_metric = selection_and_metrics(
            args.task, validation_true, validation_score
        )
        scheduler.step(selection_metric)
        improved = selection_metric > best_metric + 1e-6
        if improved:
            best_metric, best_epoch = selection_metric, epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                checkpoint_path,
                {
                    "format_version": 1,
                    "complete": False,
                    "task": args.task,
                    "fold": args.fold,
                    "epoch": epoch,
                    "best_selection_metric": best_metric,
                    "model_config": model_config,
                    "configuration": configuration,
                    "pos_weight": torch.from_numpy(pos_weight),
                    "thresholds": thresholds,
                    "validation_metrics": validation_metrics,
                    "model_state": model.state_dict(),
                },
            )
        else:
            epochs_without_improvement += 1

        row = {
            "epoch": epoch,
            "seconds": float(time.time() - epoch_start),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "validation": validation_metrics,
            "selection_metric": selection_metric,
            "improved": improved,
        }
        history.append(row)
        atomic_write_json(
            history_path,
            {
                "configuration": configuration,
                "best_epoch": best_epoch,
                "best_selection_metric": best_metric,
                "history": history,
            },
        )
        print(json.dumps({
            "task": args.task, "fold": args.fold, "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "validation_selection_metric": selection_metric,
            "best_epoch": best_epoch, "best_metric": best_metric,
            "seconds": row["seconds"],
        }, sort_keys=True), flush=True)
        if epochs_without_improvement >= args.patience:
            print(f"EARLY_STOP epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training ended without a best checkpoint.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_model(
        checkpoint["model_config"], pos_weight=checkpoint["pos_weight"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    validation_true, validation_score, validation_sources = predict(
        model, validation_loader, device
    )
    thresholds, validation_metrics, validation_selection = selection_and_metrics(
        args.task, validation_true, validation_score
    )
    test_true, test_score, test_sources = predict(model, test_loader, device)
    _, test_metrics, _ = selection_and_metrics(
        args.task, test_true, test_score, thresholds
    )
    checkpoint.update({
        "complete": True,
        "thresholds": thresholds,
        "validation_metrics": validation_metrics,
        "validation_selection_metric": validation_selection,
        "test_metrics": test_metrics,
        "history": history,
        "elapsed_seconds": float(time.time() - start_time),
    })
    atomic_torch_save(checkpoint_path, checkpoint)

    result_payload = {
        "task": args.task,
        "fold": args.fold,
        "checkpoint": str(checkpoint_path),
        "configuration": configuration,
        "best_epoch": int(checkpoint["epoch"]),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "thresholds": thresholds,
        "elapsed_seconds": checkpoint["elapsed_seconds"],
    }
    result_path = result_directory / f"fold{args.fold}_mixed_test.json"
    atomic_write_json(result_path, result_payload)
    np.savez_compressed(
        result_directory / f"fold{args.fold}_mixed_test_predictions.npz",
        y_true=test_true.astype(np.uint8),
        y_score=test_score.astype(np.float32),
        source_indices=test_sources.astype(np.int64),
        layout_ids=test_layouts.astype(np.int8),
        thresholds=np.asarray(thresholds, dtype=np.float32),
        validation_y_true=validation_true.astype(np.uint8),
        validation_y_score=validation_score.astype(np.float32),
        validation_source_indices=validation_sources.astype(np.int64),
    )
    print(f"COMPLETE checkpoint={checkpoint_path}")
    print(f"RESULT {result_path}")
    print(json.dumps(test_metrics, indent=2))
    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
