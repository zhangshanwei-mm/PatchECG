#!/usr/bin/env python3
"""Evaluate one model group and fold on both structured-missingness tests."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import argparse
import gc
import importlib
import time
from types import SimpleNamespace
from typing import Dict, List, Mapping, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from exp_common import (
    BRITS_ROOT,
    FOUNDER_SOURCE,
    GRUD_ROOT,
    MEDFORMER_ROOT,
    OURS_ROOT,
    OURS_SOURCE,
    SAITS_CHECKPOINT,
    SAITS_ROOT,
    SIMMTM_ROOT,
    TIMEXER_ROOT,
    add_sys_path,
    checkpoint_path,
    ensure_allowed_directories,
    experiment_conditions,
    iter_batches,
    load_cache,
    make_masked_condition,
    normalize_observed_numpy,
    normalize_observed_torch,
    output_complete,
    save_condition_result,
    set_seed,
    split_indices,
    torch_delta,
)


GROUP_CHOICES = (
    "projection",
    "net1d",
    "ecgfounder",
    "simmtm",
    "medformer",
    "timexer",
    "brits",
    "grud",
)
GROUP_TO_MODEL = {
    "projection": "our-Projection",
    "net1d": "our-Net1D",
    "ecgfounder": "our-ECGFounder",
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
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("spatial_blackout", "whole_lead_missing"),
        default=("spatial_blackout", "whole_lead_missing"),
    )
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def batches_tensor(signals: np.ndarray, batch_size: int):
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(signals))),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    yield from loader


def load_ours(group: str, fold: int, device: torch.device, checkpoint=None):
    add_sys_path(FOUNDER_SOURCE)
    add_sys_path(OURS_SOURCE)
    if group == "projection":
        from code_v5_projection import Projection1

        encoder = Projection1(input_dim=64, output_dim=768, bias=0.1)
    elif group == "net1d":
        from code_v5_eval import Net1D

        encoder = Net1D(
            in_channels=2,
            base_filters=16,
            ratio=1.0,
            filter_list=[16, 32, 32, 40, 40, 64, 64],
            m_blocks_list=[2, 2, 2, 2, 2, 2, 2],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            n_classes=768,
        )
    else:
        from net1d import Net1D

        encoder = Net1D(
            in_channels=1,
            base_filters=64,
            ratio=1.0,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=False,
            use_do=False,
            n_classes=768,
        )
    from my_transformer import VisionTransformer_2dembedding_v2

    classifier = VisionTransformer_2dembedding_v2(
        embed_dim=768,
        depth=3,
        num_heads=8,
        representation_size=None,
        num_classes=23,
        num_patch=15,
        channel=12,
        drop_ratio=0.0,
        attn_drop_ratio=0.0,
        drop_path_ratio=0.0,
    )
    path = checkpoint or OURS_ROOT / group / "model" / f"{fold}fold" / "checkpoint_30.pth"
    checkpoint = torch.load(path, map_location="cpu")
    encoder.load_state_dict(checkpoint["model1"], strict=True)
    classifier.load_state_dict(checkpoint["model2"], strict=True)
    return encoder.to(device).eval(), classifier.to(device).eval(), path


@torch.inference_mode()
def predict_ours(
    group: str,
    encoder: torch.nn.Module,
    classifier: torch.nn.Module,
    masked: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    normalized = normalize_observed_numpy(masked)
    patches = np.ascontiguousarray(
        np.moveaxis(normalized, 1, 2)[:, :, :960].reshape(-1, 12, 15, 64)
    )
    outputs: List[np.ndarray] = []
    for (batch,) in batches_tensor(patches, 16):
        batch = batch.to(device, non_blocking=True).float()
        missing_values = torch.isnan(batch)
        # The reference internal validation/test path retains partial boundary patches.
        missing_patches = missing_values.all(dim=-1)
        mask_channel = (~missing_values).to(batch.dtype)
        signal_channel = torch.nan_to_num(batch, nan=0.0)
        size = len(batch)
        if group == "projection":
            encoded = encoder(signal_channel)
        elif group == "net1d":
            flat_signal = signal_channel.reshape(-1, 64)
            flat_mask = mask_channel.reshape(-1, 64)
            encoded = encoder(torch.stack((flat_signal, flat_mask), dim=1))
            encoded = encoded.reshape(size, 12, 15, 768)
        else:
            flat_signal = signal_channel.reshape(-1, 64)
            encoded = encoder(flat_signal.unsqueeze(1)).reshape(size, 12, 15, 768)
        encoded = encoded.masked_fill(missing_patches.unsqueeze(-1), 0.0)
        outputs.append(torch.sigmoid(classifier(encoded)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def medformer_config() -> SimpleNamespace:
    return SimpleNamespace(
        task_name="my_classification",
        seq_len=1000,
        pred_len=0,
        enc_in=12,
        num_class=23,
        output_attention=False,
        single_channel=False,
        patch_len_list="2,4,8,8,16,16,16,16,32,32,32,32,32,32,32,32",
        augmentations=(
            "flip0.5,shuffle0.5,frequency0.1,jitter0.2,scale0.2,mask0.1,drop0.5"
        ),
        d_model=128,
        n_heads=8,
        e_layers=6,
        d_layers=1,
        d_ff=256,
        factor=1,
        dropout=0.1,
        activation="gelu",
        no_inter_attn=False,
    )


def timexer_config() -> SimpleNamespace:
    return SimpleNamespace(
        task_name="my_classificaion",
        features="M",
        seq_len=1000,
        pred_len=0,
        enc_in=12,
        num_class=23,
        use_norm=1,
        patch_len=16,
        d_model=512,
        n_heads=8,
        e_layers=1,
        d_layers=1,
        d_ff=2048,
        factor=3,
        dropout=0.1,
        embed="timeF",
        freq="h",
        activation="gelu",
        output_attention=False,
    )


def load_medformer_or_timexer(group: str, fold: int, device: torch.device, checkpoint=None):
    if group == "medformer":
        add_sys_path(MEDFORMER_ROOT)
        from models.Medformer import Model

        model = Model(medformer_config()).float()
    else:
        add_sys_path(TIMEXER_ROOT)
        from models.TimeXer import Model

        model = Model(timexer_config()).float()
    path = checkpoint or checkpoint_path(group, fold)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("complete") is not True:
        raise RuntimeError(f"Incomplete checkpoint: {path}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), path, checkpoint.get("training", {})


def time_mark(device: torch.device) -> torch.Tensor:
    axis = -0.5 + np.arange(1000, dtype=np.float32) / 999.0
    return torch.from_numpy(np.tile(axis[:, None], (1, 4))).to(device)


@torch.inference_mode()
def predict_medformer_or_timexer(
    group: str, model: torch.nn.Module, masked: np.ndarray, device: torch.device
) -> np.ndarray:
    values = np.nan_to_num(
        normalize_observed_numpy(masked), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32, copy=False)
    outputs: List[np.ndarray] = []
    base_mark = time_mark(device) if group == "timexer" else None
    for (batch,) in batches_tensor(values, 16):
        batch = batch.to(device, non_blocking=True).float()
        if group == "medformer":
            padding = torch.ones((len(batch), 1000), device=device)
            logits = model(batch, padding, None, None)
        else:
            marks = base_mark.unsqueeze(0).expand(len(batch), -1, -1)
            logits = model(batch, marks, None, None)
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def load_brits(fold: int, device: torch.device, checkpoint=None):
    add_sys_path(BRITS_ROOT / "src")
    from model import build_model

    path = checkpoint or paths.BASELINE_MODELS / "brits" / "model" / "multilabel" / f"fold{fold}" / "best.pt"
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("complete") is not True:
        raise RuntimeError(f"Incomplete BRITS checkpoint: {path}")
    model = build_model(
        checkpoint["model_config"], pos_weight=checkpoint["pos_weight"]
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), path, checkpoint.get("configuration", {})


@torch.inference_mode()
def predict_brits(
    model: torch.nn.Module, masked: np.ndarray, device: torch.device
) -> np.ndarray:
    outputs: List[np.ndarray] = []
    for (batch,) in batches_tensor(masked, 256):
        batch = normalize_observed_torch(batch.to(device).float())
        observed = torch.isfinite(batch)
        values = torch.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)
        forward_mask = observed.float()
        forward_delta = torch_delta(observed)
        backward_values = torch.flip(values, dims=(1,))
        backward_mask_bool = torch.flip(observed, dims=(1,))
        inputs = {
            "forward": {
                "X": values,
                "missing_mask": forward_mask,
                "deltas": forward_delta,
            },
            "backward": {
                "X": backward_values,
                "missing_mask": backward_mask_bool.float(),
                "deltas": torch_delta(backward_mask_bool),
            },
        }
        outputs.append(model(inputs)["probabilities"].float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def load_grud(fold: int, device: torch.device, checkpoint=None):
    add_sys_path(GRUD_ROOT)
    from model import GRUDClassifier

    path = checkpoint or paths.BASELINE_MODELS / "grud" / "model" / "subclasses" / f"grud_fold{fold}.pt"
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("task") != "subclasses":
        raise RuntimeError(f"Unexpected GRU-D checkpoint task: {path}")
    model = GRUDClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), path, checkpoint.get("training_config", {})


@torch.inference_mode()
def predict_grud(
    model: torch.nn.Module, masked: np.ndarray, device: torch.device
) -> np.ndarray:
    outputs: List[np.ndarray] = []
    for (batch,) in batches_tensor(masked, 128):
        batch = normalize_observed_torch(batch.to(device).float())
        outputs.append(torch.sigmoid(model(batch)).float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def simmtm_arguments() -> SimpleNamespace:
    return SimpleNamespace(
        training_mode="pre_train",
        masking_ratio=0.5,
        positive_nums=3,
        lm=3,
        temperature=0.2,
        pretrain_epoch=10,
        finetune_epoch=300,
    )


def load_simmtm(fold: int, device: torch.device):
    add_sys_path(SIMMTM_ROOT / "code")
    add_sys_path(SIMMTM_ROOT)
    from model import TFC, target_classifier
    from config_files.SleepEEG_Configs import Config

    configs = Config()
    model = TFC(configs, simmtm_arguments())
    classifier = target_classifier(configs)
    path = checkpoint_path("simmtm", fold)
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("complete") is not True:
        raise RuntimeError(f"Incomplete SimMTM checkpoint: {path}")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    classifier.load_state_dict(checkpoint["classifier_state"], strict=True)
    return (
        model.to(device).eval(),
        classifier.to(device).eval(),
        path,
        checkpoint.get("training", {}),
    )


@torch.inference_mode()
def predict_simmtm(
    model: torch.nn.Module,
    classifier: torch.nn.Module,
    model_input: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if model_input.ndim != 3 or model_input.shape[1:] != (1, 178):
        raise ValueError(f"Unexpected SimMTM input: {model_input.shape}")
    outputs: List[np.ndarray] = []
    for (batch,) in batches_tensor(model_input, 256):
        features, _ = model(batch.float().to(device, non_blocking=True))
        outputs.append(torch.sigmoid(classifier(features)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def simmtm_zero_input(masked: np.ndarray) -> np.ndarray:
    normalized = normalize_observed_numpy(masked)
    completed = np.nan_to_num(
        normalized, nan=0.0, posinf=0.0, neginf=0.0
    )
    return np.ascontiguousarray(
        np.moveaxis(completed, 1, 2)[:, :1, :178], dtype=np.float32
    )


def prepare_knn_training(
    all_signals: np.ndarray,
    train_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    print(f"Preparing exact KNN matrix for {len(train_indices)} records", flush=True)
    flat = np.empty((len(train_indices), 12000), dtype=np.float32)
    for start, stop in iter_batches(len(train_indices), batch_size):
        values = np.asarray(all_signals[train_indices[start:stop]], dtype=np.float32)
        means = values.mean(axis=(1, 2), keepdims=True)
        stds = values.std(axis=(1, 2), keepdims=True)
        normalized = (values - means) / stds
        flat[start:stop] = normalized.reshape(stop - start, -1)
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
    query_batch: int = 32,
    train_chunk: int = 1024,
) -> np.ndarray:
    normalized = normalize_observed_numpy(masked)
    output = np.empty((len(masked), 1, 178), dtype=np.float32)
    for start, stop in iter_batches(len(masked), query_batch):
        current = normalized[start:stop]
        finite = np.isfinite(current)
        query_np = np.nan_to_num(
            current, nan=0.0, posinf=0.0, neginf=0.0
        ).reshape(stop - start, -1)
        mask_np = finite.reshape(stop - start, -1).astype(np.float32)
        query = torch.from_numpy(query_np).to(device)
        mask = torch.from_numpy(mask_np).to(device)
        query_norm = query.square().sum(dim=1, keepdim=True)
        best_distance = torch.full(
            (stop - start, neighbors), float("inf"), device=device
        )
        best_index = torch.zeros(
            (stop - start, neighbors), dtype=torch.long, device=device
        )
        for train_start, train_stop in iter_batches(len(training), train_chunk):
            candidates = training[train_start:train_stop]
            candidate_squared = training_squared[train_start:train_stop]
            distances = (
                query_norm
                + mask.matmul(candidate_squared.transpose(0, 1))
                - 2.0 * query.matmul(candidates.transpose(0, 1))
            ).clamp_min_(0.0)
            indices = torch.arange(
                train_start, train_stop, dtype=torch.long, device=device
            ).unsqueeze(0).expand(stop - start, -1)
            combined_distance = torch.cat((best_distance, distances), dim=1)
            combined_index = torch.cat((best_index, indices), dim=1)
            best_distance, positions = torch.topk(
                combined_distance,
                k=neighbors,
                dim=1,
                largest=False,
                sorted=False,
            )
            best_index = torch.gather(combined_index, 1, positions)
        neighbor_mean = training_targets[best_index].mean(dim=1).cpu().numpy()
        target = current[:, :178, 0].copy()
        target_missing = ~np.isfinite(target)
        target[target_missing] = neighbor_mean[target_missing]
        if not np.isfinite(target).all():
            raise ValueError("KNN failed to complete the SimMTM input")
        output[start:stop, 0, :] = target
    return output


def clean_state_dict(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        normalized = str(key)
        while normalized.startswith("module."):
            normalized = normalized[len("module.") :]
        if normalized != "n_averaged":
            cleaned[normalized] = value
    return cleaned


def unwrap_state_dict(checkpoint: object) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Invalid SAITS checkpoint type: {type(checkpoint)!r}")
    for key in ("model_state_dict", "state_dict", "model", "net"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise KeyError("Could not locate SAITS state_dict")


def load_saits(device: torch.device) -> torch.nn.Module:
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
def simmtm_saits_input(
    masked: np.ndarray, model: torch.nn.Module, device: torch.device
) -> np.ndarray:
    output = np.empty((len(masked), 1, 178), dtype=np.float32)
    for start, stop in iter_batches(len(masked), 32):
        current = masked[start:stop]
        observed = np.isfinite(current).astype(np.float32)
        values = np.nan_to_num(
            current, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)
        imputed, _ = model.impute(
            {
                "X": torch.from_numpy(values).to(device),
                "missing_mask": torch.from_numpy(observed).to(device),
            }
        )
        means = imputed.mean(dim=(1, 2), keepdim=True)
        stds = imputed.std(dim=(1, 2), keepdim=True, unbiased=False).clamp_min(1e-8)
        normalized = (imputed - means) / stds
        output[start:stop, 0, :] = normalized[:, :178, 0].cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("SAITS produced a non-finite SimMTM input")
    return output


def print_smoke(model_name: str, experiment: str, condition: int, labels, scores) -> None:
    evaluable = []
    for index in range(labels.shape[1]):
        if 0 < labels[:, index].sum() < len(labels):
            evaluable.append(index)
    values = [
        roc_auc_score(labels[:, index], scores[:, index])
        for index in evaluable
    ]
    print(
        f"SMOKE model={model_name} experiment={experiment} condition={condition} "
        f"shape={scores.shape} evaluable_classes={len(evaluable)} "
        f"macro_auroc={np.mean(values):.6f}",
        flush=True,
    )


def store_or_print(
    smoke_test: bool,
    experiment: str,
    condition: int,
    model_name: str,
    fold: int,
    source_indices: np.ndarray,
    ecg_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    metadata: Mapping[str, object],
    checkpoint: Path,
    protocol: Mapping[str, object],
) -> None:
    if smoke_test:
        print_smoke(model_name, experiment, condition, labels, scores)
    else:
        save_condition_result(
            experiment,
            condition,
            model_name,
            fold,
            source_indices,
            ecg_ids,
            labels,
            scores,
            metadata,
            checkpoint,
            protocol,
        )


def evaluate_simmtm_group(
    args: argparse.Namespace,
    arrays: Mapping[str, np.ndarray],
    split: Mapping[str, np.ndarray],
    base_signals: np.ndarray,
    labels: np.ndarray,
    source_indices: np.ndarray,
    ecg_ids: np.ndarray,
    device: torch.device,
) -> None:
    model, classifier, checkpoint, training_metadata = load_simmtm(args.fold, device)
    protocol = {
        **dict(training_metadata),
        "input_lead": "I",
        "input_length": 178,
        "KNN_neighbors": 5,
        "KNN_distance": "nan-euclidean ranking over all observed 12x1000 values",
        "SAITS_checkpoint": str(SAITS_CHECKPOINT),
    }
    variants = (
        ("SimMTM", "zero"),
        ("SimMTM-KNN", "knn"),
        ("SimMTM-SAITS", "saits"),
    )
    for model_name, method in variants:
        needed = args.smoke_test or any(
            not output_complete(experiment, model_name, args.fold, condition)
            for experiment in args.experiments
            for condition in experiment_conditions(experiment)
        )
        if not needed:
            print(f"SKIP complete model={model_name} fold={args.fold}", flush=True)
            continue
        training = training_squared = training_targets = None
        saits = None
        if method == "knn":
            knn_indices = split["train"][:128] if args.smoke_test else split["train"]
            training, training_squared, training_targets = prepare_knn_training(
                arrays["signals"], knn_indices, device
            )
        elif method == "saits":
            saits = load_saits(device)
        for experiment in args.experiments:
            conditions = experiment_conditions(experiment)
            if args.smoke_test:
                conditions = conditions[:1]
            for condition in conditions:
                if not args.smoke_test and output_complete(
                    experiment, model_name, args.fold, condition
                ):
                    continue
                started = time.time()
                masked, mask_metadata = make_masked_condition(
                    base_signals, source_indices, experiment, condition
                )
                if method == "zero":
                    model_input = simmtm_zero_input(masked)
                elif method == "knn":
                    model_input = simmtm_knn_input(
                        masked,
                        training,
                        training_squared,
                        training_targets,
                        device,
                    )
                else:
                    model_input = simmtm_saits_input(masked, saits, device)
                scores = predict_simmtm(model, classifier, model_input, device)
                store_or_print(
                    args.smoke_test,
                    experiment,
                    condition,
                    model_name,
                    args.fold,
                    source_indices,
                    ecg_ids,
                    labels,
                    scores,
                    mask_metadata,
                    checkpoint,
                    protocol,
                )
                print(
                    f"DONE model={model_name} fold={args.fold} "
                    f"experiment={experiment} condition={condition} "
                    f"seconds={time.time() - started:.1f}",
                    flush=True,
                )
        del training, training_squared, training_targets, saits
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    ensure_allowed_directories()
    set_seed(20260929 + args.fold, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for {args.device}")
    arrays = load_cache("r")
    split = split_indices(arrays["labels"], arrays["folds"], args.fold)
    source_indices = split["test"]
    if args.smoke_test:
        # Use a class-diverse prefix large enough for all 23 AUROCs when possible.
        source_indices = source_indices[:256]
    base_signals = np.asarray(arrays["signals"][source_indices], dtype=np.float32)
    labels = np.asarray(arrays["labels"][source_indices], dtype=np.float32)
    ecg_ids = np.asarray(arrays["ecg_ids"][source_indices])
    print(
        f"START model={args.model} fold={args.fold} device={device} "
        f"test_records={len(source_indices)} experiments={list(args.experiments)}",
        flush=True,
    )

    if args.model == "simmtm":
        evaluate_simmtm_group(
            args,
            arrays,
            split,
            base_signals,
            labels,
            source_indices,
            ecg_ids,
            device,
        )
        return

    model_name = GROUP_TO_MODEL[args.model]
    if not args.smoke_test and all(
        output_complete(experiment, model_name, args.fold, condition)
        for experiment in args.experiments
        for condition in experiment_conditions(experiment)
    ):
        print(f"SKIP complete model={model_name} fold={args.fold}", flush=True)
        return

    if args.model in ("projection", "net1d", "ecgfounder"):
        encoder, classifier, checkpoint = load_ours(args.model, args.fold, device)
        protocol = {
            "normalization": "per-record global z-score over observed values",
            "patch_length": 64,
            "patch_count": 15,
            "partial_boundary_patch": "retained during evaluation",
        }

        def predictor(masked):
            return predict_ours(args.model, encoder, classifier, masked, device)

    elif args.model in ("medformer", "timexer"):
        model, checkpoint, training = load_medformer_or_timexer(
            args.model, args.fold, device
        )
        protocol = {
            **dict(training),
            "normalization": "per-record observed-value z-score; missing values set to zero",
        }

        def predictor(masked):
            return predict_medformer_or_timexer(args.model, model, masked, device)

    elif args.model == "brits":
        model, checkpoint, training = load_brits(args.fold, device)
        protocol = {
            **dict(training),
            "normalization": "per-record global z-score over observed values",
            "missing_representation": "values, masks, deltas in both directions",
        }

        def predictor(masked):
            return predict_brits(model, masked, device)

    else:
        model, checkpoint, training = load_grud(args.fold, device)
        protocol = {
            **dict(training),
            "normalization": "per-record global z-score over observed values",
            "missing_representation": "mask, time gaps, LOCF, empirical mean",
        }

        def predictor(masked):
            return predict_grud(model, masked, device)

    for experiment in args.experiments:
        conditions = experiment_conditions(experiment)
        if args.smoke_test:
            conditions = conditions[:1]
        for condition in conditions:
            if not args.smoke_test and output_complete(
                experiment, model_name, args.fold, condition
            ):
                continue
            started = time.time()
            masked, mask_metadata = make_masked_condition(
                base_signals, source_indices, experiment, condition
            )
            scores = predictor(masked)
            store_or_print(
                args.smoke_test,
                experiment,
                condition,
                model_name,
                args.fold,
                source_indices,
                ecg_ids,
                labels,
                scores,
                mask_metadata,
                checkpoint,
                protocol,
            )
            print(
                f"DONE model={model_name} fold={args.fold} "
                f"experiment={experiment} condition={condition} "
                f"seconds={time.time() - started:.1f}",
                flush=True,
            )
    print(f"COMPLETE model={model_name} fold={args.fold}", flush=True)


if __name__ == "__main__":
    main()
