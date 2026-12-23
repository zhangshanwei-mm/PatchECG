#!/usr/bin/env python3
"""Train, resume, evaluate, and profile one unique ablation configuration/fold."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from data_pipeline import load_fold_data
from experiment_config import (
    BASE_SEED,
    EARLY_STOPPING_PATIENCE,
    EFFECTIVE_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    EXPECTED_SPLIT_COUNTS,
    FOLD_PAIRS,
    GRAD_ACCUMULATION_STEPS,
    LABELS,
    MAX_EPOCHS,
    MICRO_BATCH_SIZE,
    SMOKE_DIR,
    canonical_config,
    config_by_job_id,
    optimizer_settings,
)
from metrics_utils import (
    compute_metrics,
    per_class_auroc,
    validation_selection_metrics,
)
from models import PatchECGModel
from runtime_utils import (
    atomic_torch_save,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    cache_environment,
    ensure_dir,
    environment_versions,
    require_inside_root,
    seed_everything,
)

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_STATE_SCOPE = "trainable_parameters_and_persistent_buffers"


class MultiLabelFocalLoss(nn.Module):
    """Reference focal loss: alpha=1, gamma=2, mean reduction."""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probability = torch.exp(-bce)
        return torch.mean(self.alpha * (1.0 - probability) ** self.gamma * bce)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_device(text: str) -> torch.device:
    device = torch.device(text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {text}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def evaluate(
    loader,
    model: PatchECGModel,
    loss_function: nn.Module,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    labels_all: List[np.ndarray] = []
    scores_all: List[np.ndarray] = []
    ids_all: List[np.ndarray] = []
    losses: List[float] = []
    with torch.inference_mode():
        for batch_index, (patches, structural, labels, ecg_ids) in enumerate(
            loader,
            start=1,
        ):
            patches = patches.to(device, non_blocking=True)
            structural = structural.to(device, non_blocking=True)
            labels_device = labels.to(device, non_blocking=True)
            logits = model(
                patches,
                structural,
                training_mask_semantics=False,
            )
            if not torch.isfinite(logits).all():
                nonfinite = int((~torch.isfinite(logits)).sum().detach().cpu())
                raise FloatingPointError(
                    f"Evaluation batch {batch_index} produced {nonfinite} "
                    f"non-finite logits; ECG IDs={ecg_ids[:8].tolist()}"
                )
            loss = loss_function(logits.float(), labels_device.float())
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Evaluation batch {batch_index} produced non-finite loss; "
                    f"ECG IDs={ecg_ids[:8].tolist()}"
                )
            scores = torch.sigmoid(logits)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(
                    f"Evaluation batch {batch_index} produced non-finite scores; "
                    f"ECG IDs={ecg_ids[:8].tolist()}"
                )
            losses.append(float(loss.detach().cpu()))
            labels_all.append(labels.numpy())
            scores_all.append(scores.cpu().numpy())
            ids_all.append(ecg_ids.numpy())
    if not labels_all:
        raise RuntimeError("Evaluation loader produced no batches")
    return (
        np.concatenate(labels_all),
        np.concatenate(scores_all),
        np.concatenate(ids_all),
        float(np.mean(losses)),
    )


def atomic_save_predictions(
    path: Path,
    **arrays: np.ndarray,
) -> None:
    require_inside_root(path)
    ensure_dir(path.parent)
    temporary = path.with_name(path.stem + f".tmp.{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_payload(
    model: PatchECGModel,
    config,
    fold: int,
    epoch: int,
    validation_macro_auroc: float,
    seed: int,
) -> Dict[str, object]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "state_scope": CHECKPOINT_STATE_SCOPE,
        "model_trainable_state": model.trainable_state_dict(),
        "config": config.as_dict(),
        "fold": fold,
        "epoch": epoch,
        "validation_macro_auroc": validation_macro_auroc,
        "seed": seed,
    }


def load_best_model(model: PatchECGModel, path: Path) -> Dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if model.config.encoder == "Net1D" and (
        checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION
        or checkpoint.get("state_scope") != CHECKPOINT_STATE_SCOPE
    ):
        raise RuntimeError(
            "Legacy checkpoint cannot reproduce best-epoch model buffers; "
            "archive it and retrain this fold with checkpoint format version 2"
        )
    model.load_trainable_state_dict(checkpoint["model_trainable_state"])
    return checkpoint

def checkpoint_metadata_is_current(payload: Dict[str, object]) -> bool:
    return (
        payload.get("format_version") == CHECKPOINT_FORMAT_VERSION
        and payload.get("state_scope") == CHECKPOINT_STATE_SCOPE
    )


def checkpoint_file_is_current(path: Path) -> bool:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(payload, dict) and checkpoint_metadata_is_current(payload)


def archive_legacy_net1d_fold(fold_dir: Path) -> Dict[str, object]:
    """Preserve legacy artifacts before a deterministic format-v2 retrain."""
    archive_dir = fold_dir / f"legacy_checkpoint_v1_{time.time_ns()}"
    ensure_dir(archive_dir)
    archived: List[str] = []
    for path in sorted(fold_dir.iterdir()):
        if not path.is_file():
            continue
        destination = archive_dir / path.name
        os.replace(path, destination)
        archived.append(path.name)
    report = {
        "status": "legacy_checkpoint_archived_for_retrain",
        "reason": (
            "Net1D BatchNorm running statistics were absent from checkpoint "
            "format version 1, so the validation-selected model was not exactly "
            "restorable."
        ),
        "required_checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "required_checkpoint_state_scope": CHECKPOINT_STATE_SCOPE,
        "archive_directory": str(archive_dir),
        "archived_files": archived,
        "unix_time": time.time(),
    }
    atomic_write_json(fold_dir / "legacy_checkpoint_recovery.json", report)
    print(
        f"LEGACY_NET1D_CHECKPOINT_ARCHIVED={archive_dir} "
        f"files={len(archived)}",
        flush=True,
    )
    return report


def prepare_fold_directory(config, fold_dir: Path, overwrite: bool) -> bool:
    """Return True when a compatible completed fold should be skipped."""
    complete_path = fold_dir / "complete.json"
    if config.encoder != "Net1D":
        if complete_path.is_file() and not overwrite:
            print(f"ALREADY_COMPLETE={fold_dir}", flush=True)
            return True
        return False

    completion_payload: Dict[str, object] = {}
    if complete_path.is_file():
        try:
            completion_payload = json.loads(
                complete_path.read_text(encoding="utf-8")
            )
        except Exception:
            completion_payload = {}
    current_complete = checkpoint_metadata_is_current(completion_payload)
    if current_complete and not overwrite:
        print(f"ALREADY_COMPLETE={fold_dir}", flush=True)
        return True

    legacy_checkpoint = any(
        path.is_file() and not checkpoint_file_is_current(path)
        for path in (
            fold_dir / "best_model.pt",
            fold_dir / "last_checkpoint.pt",
        )
    )
    if (complete_path.is_file() and not current_complete) or legacy_checkpoint:
        archive_legacy_net1d_fold(fold_dir)
    return False



def profile_inference(
    model: PatchECGModel,
    sample_batch,
    device: torch.device,
) -> Dict[str, object]:
    patches, structural, _, _ = sample_batch
    patches = patches.to(device, non_blocking=True)
    structural = structural.to(device, non_blocking=True)
    model.eval()

    def measure(batch_patches: torch.Tensor, batch_structural: torch.Tensor) -> Dict[str, float]:
        warmup = 10
        repetitions = 30
        with torch.inference_mode():
            for _ in range(warmup):
                model(
                    batch_patches,
                    batch_structural,
                    training_mask_semantics=False,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(repetitions):
                model(
                    batch_patches,
                    batch_structural,
                    training_mask_semantics=False,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
        mean_seconds = elapsed / repetitions
        batch_size = int(batch_patches.shape[0])
        return {
            "batch_size": batch_size,
            "latency_ms_per_batch": mean_seconds * 1000.0,
            "latency_ms_per_sample_amortized": mean_seconds * 1000.0 / batch_size,
            "throughput_samples_per_second": batch_size / mean_seconds,
            "warmup_iterations": warmup,
            "timed_iterations": repetitions,
        }

    fixed = measure(patches[:EVAL_BATCH_SIZE], structural[:EVAL_BATCH_SIZE])
    single = measure(patches[:1], structural[:1])
    return {"fixed_batch": fixed, "single_sample": single}


def estimate_flops(
    model: PatchECGModel,
    sample_batch,
    device: torch.device,
) -> Dict[str, object]:
    patches, structural, _, _ = sample_batch
    patches = patches[:1].to(device)
    structural = structural[:1].to(device)
    try:
        from torch.utils.flop_counter import FlopCounterMode

        model.eval()
        counter = FlopCounterMode(display=False)
        with torch.inference_mode(), counter:
            model(patches, structural, training_mask_semantics=False)
        flops = int(counter.get_total_flops())
        return {
            "flops_per_sample": flops,
            "macs_per_sample_approx": flops / 2.0,
            "method": "torch.utils.flop_counter.FlopCounterMode",
            "qualification": (
                "Counts operators supported by PyTorch's flop registry; sorting, "
                "masking, indexing, and elementwise S3 operations may be omitted."
            ),
        }
    except Exception as error:
        return {
            "flops_per_sample": None,
            "macs_per_sample_approx": None,
            "method": "unavailable",
            "reason": f"{type(error).__name__}: {error}",
        }


def run_smoke(config, device: torch.device) -> None:
    canonical = canonical_config(config)
    if canonical.job_id != config.job_id:
        raise ValueError("Smoke tests run only on canonical configurations")
    report_path = SMOKE_DIR / config.category / config.encoder / f"{config.name}.json"
    ensure_dir(report_path.parent)
    if report_path.is_file():
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
            if existing.get("status") == "ok":
                print(f"SMOKE_ALREADY_OK={report_path}", flush=True)
                return
        except Exception:
            pass

    seed = BASE_SEED + 1
    seed_everything(seed)
    fold_data = load_fold_data(config, 1, device, smoke=True)
    model = PatchECGModel(config).to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=optimizer_settings(config.encoder)[0],
        weight_decay=optimizer_settings(config.encoder)[1],
    )
    loss_function = MultiLabelFocalLoss()
    patches, structural, labels, _ = next(iter(fold_data.train_loader))
    patches = patches.to(device)
    structural = structural.to(device)
    labels = labels.to(device)
    model.train()
    logits = model(patches, structural, training_mask_semantics=True)
    loss = loss_function(logits.float(), labels.float())
    if logits.shape != (len(labels), len(LABELS)) or not torch.isfinite(loss):
        raise RuntimeError(
            f"Invalid smoke output shape/loss: {tuple(logits.shape)}, {loss.item()}"
        )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    validation_labels, validation_scores, _, validation_loss = evaluate(
        fold_data.validation_loader, model, loss_function, device
    )
    temporary = report_path.with_suffix(".roundtrip.pt")
    try:
        atomic_torch_save(
            temporary,
            {"model_trainable_state": model.trainable_state_dict()},
        )
        roundtrip = torch.load(temporary, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(roundtrip["model_trainable_state"])
    finally:
        temporary.unlink(missing_ok=True)

    report = {
        "status": "ok",
        "job_id": config.job_id,
        "seed": seed,
        "train_batch_shape": list(patches.shape),
        "structural_mask_shape": list(structural.shape),
        "logit_shape": list(logits.shape),
        "training_loss": float(loss.detach().cpu()),
        "validation_loss": validation_loss,
        "validation_score_shape": list(validation_scores.shape),
        "validation_label_shape": list(validation_labels.shape),
        "model": model.model_metadata(),
        "device": str(device),
        "cache_environment": cache_environment(),
        "versions": environment_versions(),
    }
    atomic_write_json(report_path, report)
    print(f"SMOKE_TEST_OK={report_path}", flush=True)


def run_training(config, fold: int, device: torch.device, overwrite: bool) -> None:
    canonical = canonical_config(config)
    if canonical.job_id != config.job_id:
        raise ValueError(
            f"Train the canonical job {canonical.job_id}, not alias {config.job_id}"
        )

    fold_dir = config.result_dir / f"fold_{fold}"
    ensure_dir(fold_dir)
    if prepare_fold_directory(config, fold_dir, overwrite):
        return
    complete_path = fold_dir / "complete.json"

    seed = BASE_SEED + fold
    seed_everything(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    fold_data = load_fold_data(config, fold, device, smoke=False)
    model = PatchECGModel(config).to(device)
    learning_rate, weight_decay = optimizer_settings(config.encoder)
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    # The reference passes the zero-based epoch index to this scheduler. Preserve
    # that schedule for consistency rather than silently changing optimization.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=10,
    )
    loss_function = MultiLabelFocalLoss()

    validation_fold, test_fold = FOLD_PAIRS[fold]
    config_payload = {
        **config.as_dict(),
        "canonical_job_id": canonical.job_id,
        "fold": fold,
        "validation_strat_fold": validation_fold,
        "test_strat_fold": test_fold,
        "seed": seed,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUMULATION_STEPS,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer": "Adam",
        "scheduler": (
            "ReduceLROnPlateau(mode=min,factor=0.1,patience=10), "
            "stepped with zero-based epoch index to match reference"
        ),
        "loss": "MultiLabelFocalLoss(alpha=1,gamma=2,reduction=mean)",
        "checkpoint_selection": "maximum validation macro AUROC",
        "test_used_for_selection": False,
        "train_samples_reference": int(EXPECTED_SPLIT_COUNTS[fold][0]),
        "train_samples_used": int(len(fold_data.train_indices)),
        "validation_samples": int(len(fold_data.validation_indices)),
        "test_samples": int(len(fold_data.test_indices)),
        "device": str(device),
        "versions": environment_versions(),
        "cache_environment": cache_environment(),
        "model": model.model_metadata(),
    }
    atomic_write_json(fold_dir / "config.json", config_payload)
    print(json.dumps(config_payload, indent=2), flush=True)

    last_path = fold_dir / "last_checkpoint.pt"
    best_path = fold_dir / "best_model.pt"
    start_epoch = 1
    best_epoch = 0
    best_validation_macro = -math.inf
    epochs_without_improvement = 0
    history: List[Dict[str, object]] = []
    previous_training_seconds = 0.0

    if last_path.is_file() and not overwrite:
        resume = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(resume["model_trainable_state"])
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        start_epoch = int(resume["epoch"]) + 1
        best_epoch = int(resume["best_epoch"])
        best_validation_macro = float(resume["best_validation_macro"])
        epochs_without_improvement = int(resume["epochs_without_improvement"])
        history = list(resume["history"])
        previous_training_seconds = float(resume.get("training_seconds", 0.0))
        print(f"RESUMING_FROM_EPOCH={start_epoch}", flush=True)

    total_start = time.perf_counter()
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_seed = seed + epoch * 100003
        np.random.seed(epoch_seed)
        torch.manual_seed(epoch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(epoch_seed)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        raw_losses: List[float] = []
        update_count = 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_start = time.perf_counter()
        for batch_index, (patches, structural, labels, _) in enumerate(
            fold_data.train_loader,
            start=1,
        ):
            patches = patches.to(device, non_blocking=True)
            structural = structural.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(patches, structural, training_mask_semantics=True)
            if not torch.isfinite(logits).all():
                nonfinite = int((~torch.isfinite(logits)).sum().detach().cpu())
                raise FloatingPointError(
                    f"Training epoch {epoch}, batch {batch_index} produced "
                    f"{nonfinite} non-finite logits"
                )
            raw_loss = loss_function(logits.float(), labels.float())
            if not torch.isfinite(raw_loss):
                raise FloatingPointError(
                    f"Training epoch {epoch}, batch {batch_index} produced "
                    "non-finite loss"
                )
            (raw_loss / GRAD_ACCUMULATION_STEPS).backward()
            raw_losses.append(float(raw_loss.detach().cpu()))
            if batch_index % GRAD_ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_count += 1
        if len(fold_data.train_loader) % GRAD_ACCUMULATION_STEPS:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_count += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start

        validation_labels, validation_scores, _, validation_loss = evaluate(
            fold_data.validation_loader,
            model,
            loss_function,
            device,
        )
        validation_aurocs = per_class_auroc(
            validation_labels, validation_scores
        )
        validation_macro = float(np.nanmean(validation_aurocs))
        validation_micro = float(
            __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(
                validation_labels, validation_scores, average="micro"
            )
        )
        scheduler.step(float(epoch - 1))
        current_lr = float(optimizer.param_groups[0]["lr"])

        improved = validation_macro > best_validation_macro
        if improved:
            best_validation_macro = validation_macro
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_torch_save(
                best_path,
                checkpoint_payload(
                    model,
                    config,
                    fold,
                    epoch,
                    validation_macro,
                    seed,
                ),
            )
        else:
            epochs_without_improvement += 1

        history_row = {
            "epoch": epoch,
            "train_loss": float(np.mean(raw_losses)),
            "validation_loss": validation_loss,
            "validation_macro_auroc": validation_macro,
            "validation_micro_auroc": validation_micro,
            "learning_rate": current_lr,
            "optimizer_updates": update_count,
            "micro_batches": len(raw_losses),
            "epoch_training_seconds": epoch_seconds,
            "improved": improved,
        }
        history.append(history_row)
        elapsed_training = previous_training_seconds + (
            time.perf_counter() - total_start
        )
        atomic_torch_save(
            last_path,
            {
                **checkpoint_payload(
                    model,
                    config,
                    fold,
                    epoch,
                    validation_macro,
                    seed,
                ),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_epoch": best_epoch,
                "best_validation_macro": best_validation_macro,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "training_seconds": elapsed_training,
            },
        )
        atomic_write_csv(fold_dir / "history.csv", history)
        print(
            f"epoch={epoch:02d}/{MAX_EPOCHS:02d} "
            f"train_loss={history_row['train_loss']:.8f} "
            f"val_loss={validation_loss:.8f} "
            f"val_macro_auroc={validation_macro:.6f} "
            f"lr={current_lr:.8g} updates={update_count} "
            f"seconds={epoch_seconds:.2f} best_epoch={best_epoch}",
            flush=True,
        )
        if (
            EARLY_STOPPING_PATIENCE > 0
            and epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        ):
            print(f"EARLY_STOP_AT_EPOCH={epoch}", flush=True)
            break

    if not best_path.is_file():
        raise RuntimeError("Training completed without a best-model checkpoint")
    best_checkpoint = load_best_model(model, best_path)
    model.to(device)
    validation_labels, validation_scores, validation_ids, validation_loss = evaluate(
        fold_data.validation_loader,
        model,
        loss_function,
        device,
    )
    test_labels, test_scores, test_ids, test_loss = evaluate(
        fold_data.test_loader,
        model,
        loss_function,
        device,
    )
    (
        validation_metrics,
        thresholds,
        validation_per_class,
    ) = validation_selection_metrics(validation_labels, validation_scores)
    test_metrics, test_per_class = compute_metrics(
        test_labels, test_scores, thresholds
    )

    per_class_rows: List[Dict[str, object]] = []
    for split, rows in (
        ("validation", validation_per_class),
        ("test", test_per_class),
    ):
        for row in rows:
            per_class_rows.append({"split": split, **row})
    atomic_write_csv(fold_dir / "per_class_metrics.csv", per_class_rows)
    atomic_write_csv(
        fold_dir / "thresholds.csv",
        [
            {
                "class_index": index,
                "class_name": label,
                "validation_selected_threshold": float(thresholds[index]),
            }
            for index, label in enumerate(LABELS)
        ],
    )
    atomic_save_predictions(
        fold_dir / "predictions.npz",
        validation_ecg_ids=validation_ids,
        validation_labels=validation_labels,
        validation_scores=validation_scores.astype(np.float32),
        test_ecg_ids=test_ids,
        test_labels=test_labels,
        test_scores=test_scores.astype(np.float32),
        thresholds=np.asarray(thresholds, dtype=np.float32),
    )

    sample_batch = next(iter(fold_data.test_loader))
    inference = profile_inference(model, sample_batch, device)
    flop_report = estimate_flops(model, sample_batch, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        hardware = torch.cuda.get_device_name(device)
    else:
        peak_allocated = 0
        peak_reserved = 0
        hardware = "CPU"

    model_metadata = model.model_metadata()
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    trainable_parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    training_seconds = float(
        sum(float(row["epoch_training_seconds"]) for row in history)
    )
    cost = {
        **model_metadata,
        "model_parameter_bytes_fp32": int(parameter_bytes),
        "trainable_parameter_bytes_fp32": int(trainable_parameter_bytes),
        "saved_checkpoint_bytes": int(best_path.stat().st_size),
        "mean_epoch_training_seconds": float(
            np.mean([row["epoch_training_seconds"] for row in history])
        ),
        "std_epoch_training_seconds": float(
            np.std([row["epoch_training_seconds"] for row in history], ddof=1)
            if len(history) > 1
            else 0.0
        ),
        "total_epoch_training_seconds": training_seconds,
        "peak_gpu_memory_allocated_bytes": peak_allocated,
        "peak_gpu_memory_reserved_bytes": peak_reserved,
        "inference": inference,
        "flops": flop_report,
        "hardware": hardware,
        "timing_batch_size": EVAL_BATCH_SIZE,
    }
    atomic_write_json(fold_dir / "cost.json", cost)

    metrics_payload = {
        "job_id": config.job_id,
        "fold": fold,
        "best_validation_epoch": int(best_checkpoint["epoch"]),
        "validation_loss": validation_loss,
        "test_loss": test_loss,
        **{f"validation_{key}": value for key, value in validation_metrics.items()},
        **{f"test_{key}": value for key, value in test_metrics.items()},
        "threshold_selection_split": "validation",
        "test_used_for_selection": False,
        "seed": seed,
    }
    atomic_write_json(fold_dir / "metrics.json", metrics_payload)
    atomic_write_json(
        complete_path,
        {
            "status": "complete",
            "job_id": config.job_id,
            "fold": fold,
            "best_validation_epoch": int(best_checkpoint["epoch"]),
            "checkpoint_format_version": int(best_checkpoint["format_version"]),
            "checkpoint_state_scope": best_checkpoint["state_scope"],
            "best_validation_macro_auroc": validation_metrics["macro_auroc"],
            "test_macro_auroc": test_metrics["macro_auroc"],
            "completed_unix_time": time.time(),
        },
    )
    last_path.unlink(missing_ok=True)
    print(json.dumps(metrics_payload, indent=2), flush=True)
    print(f"FOLD_COMPLETE={fold_dir}", flush=True)


def main() -> None:
    args = parse_args()
    cache_environment()
    config = config_by_job_id(args.job_id)
    canonical = canonical_config(config)
    if canonical.job_id != config.job_id:
        raise ValueError(
            f"{config.job_id} aliases {canonical.job_id}; run the canonical job"
        )
    device = resolve_device(args.device)
    failure_dir = (
        SMOKE_DIR / config.category / config.encoder
        if args.smoke_test
        else config.result_dir / f"fold_{args.fold}"
    )
    ensure_dir(failure_dir)
    failure_path = (
        failure_dir / f"{config.name}.failure.json"
        if args.smoke_test
        else failure_dir / "failure.json"
    )
    try:
        if args.smoke_test:
            run_smoke(config, device)
        else:
            run_training(config, args.fold, device, args.overwrite)
        failure_path.unlink(missing_ok=True)
    except Exception as error:
        atomic_write_json(
            failure_path,
            {
                "status": "failed",
                "job_id": config.job_id,
                "fold": None if args.smoke_test else args.fold,
                "smoke_test": args.smoke_test,
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "unix_time": time.time(),
            },
        )
        traceback.print_exc()
        print(f"FAILURE_RECORDED={failure_path}", flush=True)
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
