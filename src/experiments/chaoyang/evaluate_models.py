#!/usr/bin/env python3
"""Evaluate one model/fold on the fixed Chaoyang-400 external cohort."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import argparse
import gc
import importlib
from typing import Dict, List, Mapping, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from exp_common import (
    BASE_SEED,
    BRITS_ROOT,
    FOUNDER_CHECKPOINT,
    GRUD_ROOT,
    PREDICTION_ROOT,
    RESULT_ROOT,
    SAITS_CHECKPOINT,
    SAITS_ROOT,
    SIMMTM_ROOT,
    add_sys_path,
    atomic_write_json,
    atomic_write_npz,
    binary_metrics,
    checkpoint_path,
    ensure_directories,
    find_threshold,
    iter_batches,
    load_chaoyang,
    load_ptbxl,
    normalize_observed_numpy,
    normalize_observed_torch,
    result_complete,
    save_fold_result,
    set_seed,
    split_indices,
    torch_delta,
)
from train_models import (
    build_ecgfounder,
    build_medformer,
    build_patchecg,
    build_timexer,
    import_simmtm,
    patch_forward,
    simmtm_arguments,
    time_mark,
)


GROUP_CHOICES = ("patchecg", "ecgfounder", "simmtm", "medformer", "timexer", "brits", "grud")
GROUP_TO_METHOD = {
    "patchecg": "PatchECG",
    "ecgfounder": "ECGFounder",
    "medformer": "Medformer",
    "timexer": "TimeXer",
    "brits": "BRITS",
    "grud": "GRU-D",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=GROUP_CHOICES)
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def tensor_batches(signals: np.ndarray, batch_size: int):
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(signals))),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=False,
    )
    yield from loader


@torch.inference_mode()
def predict_patchecg(encoder, classifier, signals: np.ndarray, device: torch.device) -> np.ndarray:
    outputs = []
    for (batch,) in tensor_batches(signals, 64):
        logits = patch_forward(encoder, classifier, batch.float().to(device))
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def calibrate_patchecg_complete_validation(
    fold: int,
    encoder: torch.nn.Module,
    classifier: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    validation_indices: np.ndarray,
    device: torch.device,
) -> Tuple[float, Dict[str, float | int], Path]:
    """Calibrate for the complete-input external task without using external labels."""
    indices = np.asarray(validation_indices, dtype=np.int64)
    signals = np.asarray(arrays["signals"][indices], dtype=np.float32)
    labels = np.asarray(arrays["labels"]).reshape(-1)[indices].astype(np.int64, copy=False)
    scores = predict_patchecg(encoder, classifier, signals, device)
    threshold = find_threshold(labels, scores)
    metrics = binary_metrics(labels, scores, threshold)
    json_path = RESULT_ROOT / "calibration" / "patchecg" / f"fold{fold}.json"
    npz_path = PREDICTION_ROOT / "calibration" / "patchecg" / f"fold{fold}.npz"
    atomic_write_npz(
        npz_path,
        indices=indices,
        ecg_ids=np.asarray(arrays["ecg_ids"])[indices],
        labels=labels,
        scores=scores,
        threshold=np.asarray(threshold, dtype=np.float32),
    )
    atomic_write_json(
        json_path,
        {
            "complete": True,
            "method": "PatchECG",
            "fold": fold,
            "input_condition": "complete PTB-XL validation ECGs (no artificial layout masking)",
            "selection_rule": "0.01..0.99 grid maximizing balanced accuracy; ties resolved toward 0.50",
            "external_labels_used": False,
            "metrics": metrics,
            "prediction_path": str(npz_path),
        },
    )
    print(
        f"CALIBRATED PatchECG fold={fold} complete_validation_n={len(labels)} "
        f"threshold={threshold:.2f} balanced_accuracy="
        f"{(float(metrics['recall']) + float(metrics['specificity'])) / 2.0:.6f}",
        flush=True,
    )
    return threshold, metrics, json_path


@torch.inference_mode()
def predict_ecgfounder(model, signals: np.ndarray, device: torch.device) -> np.ndarray:
    normalized = np.nan_to_num(normalize_observed_numpy(signals), nan=0.0, posinf=0.0, neginf=0.0)
    outputs = []
    for (batch,) in tensor_batches(normalized, 64):
        logits = model(batch.float().to(device).transpose(1, 2)).reshape(-1)
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


@torch.inference_mode()
def predict_medformer_or_timexer(group: str, model, signals: np.ndarray, device: torch.device) -> np.ndarray:
    normalized = np.nan_to_num(normalize_observed_numpy(signals), nan=0.0, posinf=0.0, neginf=0.0)
    outputs = []
    mark = time_mark(device) if group == "timexer" else None
    for (batch,) in tensor_batches(normalized, 32):
        batch = batch.float().to(device)
        if group == "medformer":
            padding = torch.ones((len(batch), 1000), device=device)
            logits = model(batch, padding, None, None).reshape(-1)
        else:
            marks = mark.unsqueeze(0).expand(len(batch), -1, -1)
            logits = model(batch, marks, None, None).reshape(-1)
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def load_trained_standard(group: str, fold: int, device: torch.device):
    path = checkpoint_path(group, fold)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("complete") is not True or int(checkpoint.get("fold", -1)) != fold:
        raise RuntimeError(f"Invalid checkpoint: {path}")
    states = checkpoint["states"]
    if group == "patchecg":
        encoder, classifier = build_patchecg()
        encoder.load_state_dict(states["encoder"], strict=True)
        classifier.load_state_dict(states["classifier"], strict=True)
        return (encoder.to(device).eval(), classifier.to(device).eval()), checkpoint, path
    if group == "ecgfounder":
        model = build_ecgfounder(device)
    elif group == "medformer":
        model = build_medformer()
    else:
        model = build_timexer()
    model.load_state_dict(states["model"], strict=True)
    return model.to(device).eval(), checkpoint, path


def load_simmtm(fold: int, device: torch.device):
    TFC, TargetClassifier, Config, _ = import_simmtm()
    configs = Config()
    configs.num_classes_target = 1
    model = TFC(configs, simmtm_arguments())
    classifier = TargetClassifier(configs)
    path = checkpoint_path("simmtm", fold)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("complete") is not True:
        raise RuntimeError(f"Invalid checkpoint: {path}")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    classifier.load_state_dict(checkpoint["classifier_state"], strict=True)
    return model.to(device).eval(), classifier.to(device).eval(), checkpoint, path


@torch.inference_mode()
def predict_simmtm(model, classifier, model_input: np.ndarray, device: torch.device) -> np.ndarray:
    outputs = []
    for (batch,) in tensor_batches(model_input, 256):
        features, _ = model(batch.float().to(device))
        outputs.append(torch.sigmoid(classifier(features).reshape(-1)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def simmtm_zero_input(masked: np.ndarray) -> np.ndarray:
    normalized = normalize_observed_numpy(masked)
    completed = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(np.moveaxis(completed, 1, 2)[:, :1, :178], dtype=np.float32)


def prepare_knn_training(
    signals: np.ndarray, train_indices: np.ndarray, device: torch.device, batch_size: int = 256
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    print(f"Preparing exact KNN reference matrix from {len(train_indices)} PTB-XL records", flush=True)
    flat = np.empty((len(train_indices), 12000), dtype=np.float32)
    for start, stop in iter_batches(len(train_indices), batch_size):
        values = np.asarray(signals[train_indices[start:stop]], dtype=np.float32)
        normalized = normalize_observed_numpy(values)
        flat[start:stop] = np.nan_to_num(normalized, nan=0.0).reshape(stop - start, -1)
    training = torch.from_numpy(flat).to(device)
    del flat
    squared = training.square()
    targets = training.view(-1, 1000, 12)[:, :178, 0]
    return training, squared, targets


@torch.inference_mode()
def simmtm_knn_input(
    masked: np.ndarray,
    training: torch.Tensor,
    training_squared: torch.Tensor,
    training_targets: torch.Tensor,
    device: torch.device,
    neighbors: int = 5,
) -> np.ndarray:
    normalized = normalize_observed_numpy(masked)
    output = np.empty((len(masked), 1, 178), dtype=np.float32)
    for start, stop in iter_batches(len(masked), 32):
        current = normalized[start:stop]
        finite = np.isfinite(current)
        query = torch.from_numpy(np.nan_to_num(current, nan=0.0).reshape(stop - start, -1)).to(device)
        observed = torch.from_numpy(finite.reshape(stop - start, -1).astype(np.float32)).to(device)
        query_norm = query.square().sum(dim=1, keepdim=True)
        best_distance = torch.full((stop - start, neighbors), float("inf"), device=device)
        best_index = torch.zeros((stop - start, neighbors), dtype=torch.long, device=device)
        for train_start, train_stop in iter_batches(len(training), 1024):
            candidates = training[train_start:train_stop]
            candidate_squared = training_squared[train_start:train_stop]
            distances = (
                query_norm
                + observed.matmul(candidate_squared.transpose(0, 1))
                - 2.0 * query.matmul(candidates.transpose(0, 1))
            ).clamp_min_(0.0)
            indices = torch.arange(train_start, train_stop, device=device).view(1, -1).expand(stop - start, -1)
            combined_distance = torch.cat((best_distance, distances), dim=1)
            combined_index = torch.cat((best_index, indices), dim=1)
            best_distance, positions = torch.topk(combined_distance, k=neighbors, dim=1, largest=False, sorted=False)
            best_index = torch.gather(combined_index, 1, positions)
        neighbor_mean = training_targets[best_index].mean(dim=1).cpu().numpy()
        target = current[:, :178, 0].copy()
        target_missing = ~np.isfinite(target)
        target[target_missing] = neighbor_mean[target_missing]
        if not np.isfinite(target).all():
            raise ValueError("KNN imputation left non-finite values")
        output[start:stop, 0, :] = target
    return output


def clean_state_dict(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for key, value in state.items():
        name = str(key)
        while name.startswith("module."):
            name = name[len("module.") :]
        if name != "n_averaged":
            cleaned[name] = value
    return cleaned


def unwrap_state_dict(checkpoint: object) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(type(checkpoint).__name__)
    for key in ("model_state_dict", "state_dict", "model", "net"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise KeyError("SAITS state_dict not found")


def load_saits(device: torch.device):
    add_sys_path(SAITS_ROOT)
    SAITS = importlib.import_module("modeling.saits").SAITS
    model = SAITS(
        n_groups=2,
        n_group_inner_layers=1,
        d_time=1000,
        d_feature=12,
        d_model=256,
        d_inner=128,
        n_head=4,
        d_k=64,
        d_v=64,
        dropout=0.1,
        input_with_mask=True,
        param_sharing_strategy="inner_group",
        MIT=True,
        diagonal_attention_mask=True,
        device=device,
    )
    checkpoint = torch.load(SAITS_CHECKPOINT, map_location="cpu")
    model.load_state_dict(clean_state_dict(unwrap_state_dict(checkpoint)), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def simmtm_saits_input(masked: np.ndarray, model, device: torch.device) -> np.ndarray:
    output = np.empty((len(masked), 1, 178), dtype=np.float32)
    for start, stop in iter_batches(len(masked), 32):
        current = masked[start:stop]
        observed = np.isfinite(current).astype(np.float32)
        values = np.nan_to_num(current, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        imputed, _ = model.impute(
            {"X": torch.from_numpy(values).to(device), "missing_mask": torch.from_numpy(observed).to(device)}
        )
        mean = imputed.mean(dim=(1, 2), keepdim=True)
        std = imputed.std(dim=(1, 2), keepdim=True, unbiased=False).clamp_min(1e-8)
        output[start:stop, 0, :] = ((imputed - mean) / std)[:, :178, 0].cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("SAITS produced non-finite values")
    return output


def load_brits(fold: int, device: torch.device):
    add_sys_path(BRITS_ROOT / "src")
    from model import build_model

    path = paths.BASELINE_MODELS / "brits" / "model" / "AF" / f"fold{fold}" / "best.pt"
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("complete") is not True or checkpoint.get("task") != "af":
        raise RuntimeError(f"Invalid BRITS AF checkpoint: {path}")
    model = build_model(checkpoint["model_config"], pos_weight=checkpoint["pos_weight"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint, path


@torch.inference_mode()
def predict_brits(model, signals: np.ndarray, device: torch.device) -> np.ndarray:
    outputs = []
    for (batch,) in tensor_batches(signals, 256):
        batch = normalize_observed_torch(batch.float().to(device))
        observed = torch.isfinite(batch)
        values = torch.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)
        backward_observed = torch.flip(observed, dims=(1,))
        inputs = {
            "forward": {"X": values, "missing_mask": observed.float(), "deltas": torch_delta(observed)},
            "backward": {
                "X": torch.flip(values, dims=(1,)),
                "missing_mask": backward_observed.float(),
                "deltas": torch_delta(backward_observed),
            },
        }
        outputs.append(model(inputs)["probabilities"].reshape(-1).float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def load_grud(fold: int, device: torch.device):
    add_sys_path(GRUD_ROOT)
    from model import GRUDClassifier

    path = paths.BASELINE_MODELS / "grud" / "model" / "AF" / f"grud_fold{fold}.pt"
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("task") != "af":
        raise RuntimeError(f"Invalid GRU-D AF checkpoint: {path}")
    model = GRUDClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint, path


@torch.inference_mode()
def predict_grud(model, signals: np.ndarray, device: torch.device) -> np.ndarray:
    outputs = []
    for (batch,) in tensor_batches(signals, 128):
        batch = normalize_observed_torch(batch.float().to(device))
        outputs.append(torch.sigmoid(model(batch).reshape(-1)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def save_or_print(
    args: argparse.Namespace,
    method: str,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    checkpoint: Path,
    cohort: Mapping[str, np.ndarray],
    protocol: Mapping[str, object],
) -> None:
    if scores.shape != (400,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid external scores for {method}: {scores.shape}")
    print(
        f"PREDICTED method={method} fold={args.fold} n={len(scores)} "
        f"score_min={scores.min():.6f} score_max={scores.max():.6f} threshold={threshold:.4f}",
        flush=True,
    )
    if not args.smoke_test:
        save_fold_result(method, args.fold, labels, scores, threshold, checkpoint, cohort, protocol)


def evaluate_simmtm(args, cohort, arrays, split, device) -> None:
    methods = ("SimMTM", "SimMTM-KNN", "SimMTM-SAITS")
    if not args.force and not args.smoke_test and all(result_complete(method, args.fold) for method in methods):
        print(f"SKIP complete SimMTM variants fold={args.fold}", flush=True)
        return
    model, classifier, checkpoint, path = load_simmtm(args.fold, device)
    threshold = float(checkpoint["threshold"])
    base_protocol = {
        "threshold_source": "PTB-XL fold-specific internal validation set",
        "external_threshold_tuning": False,
        "input_lead": "I",
        "input_length": 178,
        "shared_classifier_across_imputation_variants": True,
    }
    signals = cohort["signals"]
    if args.force or args.smoke_test or not result_complete("SimMTM", args.fold):
        scores = predict_simmtm(model, classifier, simmtm_zero_input(signals), device)
        save_or_print(args, "SimMTM", cohort["labels"], scores, threshold, path, cohort, {**base_protocol, "missing_value_method": "zero after observed-value normalization"})
    if args.force or args.smoke_test or not result_complete("SimMTM-KNN", args.fold):
        training, squared, targets = prepare_knn_training(arrays["signals"], split["train"], device)
        knn_input = simmtm_knn_input(signals, training, squared, targets, device)
        scores = predict_simmtm(model, classifier, knn_input, device)
        save_or_print(args, "SimMTM-KNN", cohort["labels"], scores, threshold, path, cohort, {**base_protocol, "missing_value_method": "exact 5-nearest-neighbor imputation from fold training records"})
        del training, squared, targets, knn_input
        torch.cuda.empty_cache()
    if args.force or args.smoke_test or not result_complete("SimMTM-SAITS", args.fold):
        saits = load_saits(device)
        saits_input = simmtm_saits_input(signals, saits, device)
        scores = predict_simmtm(model, classifier, saits_input, device)
        save_or_print(args, "SimMTM-SAITS", cohort["labels"], scores, threshold, path, cohort, {**base_protocol, "missing_value_method": "pretrained SAITS imputation", "saits_checkpoint": str(SAITS_CHECKPOINT)})
        del saits, saits_input
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    ensure_directories()
    set_seed(BASE_SEED + args.fold, deterministic=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable: {args.device}")
    method = GROUP_TO_METHOD.get(args.model)
    if method and not args.force and not args.smoke_test and result_complete(method, args.fold):
        print(f"SKIP complete method={method} fold={args.fold}", flush=True)
        return
    cohort = load_chaoyang()
    arrays = load_ptbxl("r")
    split = split_indices(arrays["folds"], args.fold)
    print(f"START evaluation model={args.model} fold={args.fold} device={device}", flush=True)
    if args.model == "simmtm":
        evaluate_simmtm(args, cohort, arrays, split, device)
        return
    protocol = {"threshold_source": "PTB-XL fold-specific internal validation set", "external_threshold_tuning": False}
    if args.model in ("patchecg", "ecgfounder", "medformer", "timexer"):
        loaded, checkpoint, path = load_trained_standard(args.model, args.fold, device)
        threshold = float(checkpoint["threshold"])
        if args.model == "patchecg":
            encoder, classifier = loaded
            if not args.smoke_test:
                threshold, calibration_metrics, calibration_path = calibrate_patchecg_complete_validation(
                    args.fold, encoder, classifier, arrays, split["validation"], device
                )
            scores = predict_patchecg(encoder, classifier, cohort["signals"], device)
            protocol.update(
                {
                    "input": "raw amplitude plus explicit observation mask",
                    "training_missingness": "independent random contiguous 0%-80% segment per lead",
                    "checkpoint_selection_input": "deterministic mixed missing-layout PTB-XL validation set",
                    "checkpoint_threshold_on_mixed_layout_validation": float(checkpoint["threshold"]),
                    "threshold_source": "same fold's complete-input PTB-XL validation set",
                    "threshold_calibration_metrics": calibration_metrics if not args.smoke_test else None,
                    "threshold_calibration_path": str(calibration_path) if not args.smoke_test else None,
                    "threshold_condition_matched_to_external_completeness": True,
                }
            )
        elif args.model == "ecgfounder":
            scores = predict_ecgfounder(loaded, cohort["signals"], device)
            protocol.update({"input": "per-record observed-value z-score, missing values filled with zero", "pretrained_checkpoint": str(FOUNDER_CHECKPOINT)})
        else:
            scores = predict_medformer_or_timexer(args.model, loaded, cohort["signals"], device)
            protocol.update({"input": "per-record observed-value z-score, missing values filled with zero"})
    elif args.model == "brits":
        loaded, checkpoint, path = load_brits(args.fold, device)
        threshold = float(np.asarray(checkpoint["thresholds"]).reshape(-1)[0])
        scores = predict_brits(loaded, cohort["signals"], device)
        protocol.update({"checkpoint_source": "existing independently trained binary-AF five-fold run", "missing_value_model": "bidirectional recurrent imputation"})
    else:
        loaded, checkpoint, path = load_grud(args.fold, device)
        threshold = float(np.asarray(checkpoint["thresholds"]).reshape(-1)[0])
        scores = predict_grud(loaded, cohort["signals"], device)
        protocol.update({"checkpoint_source": "existing independently trained binary-AF five-fold run", "missing_value_model": "GRU-D decay"})
    save_or_print(args, method, cohort["labels"], scores, threshold, path, cohort, protocol)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"COMPLETE evaluation method={method} fold={args.fold}", flush=True)


if __name__ == "__main__":
    main()
