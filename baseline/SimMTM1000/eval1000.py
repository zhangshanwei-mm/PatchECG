from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import patchecg_paths as paths
D = paths.OUTPUT / "baseline/SimMTM1000"
sys.path.insert(0, str(paths.SRC / "experiments/missingness"))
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


def batches_tensor(signals: np.ndarray, batch_size: int):
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(signals))),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    yield from loader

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


def load_simmtm(fold: int, device: torch.device, checkpoint=None):
    add_sys_path(SIMMTM_ROOT / "code")
    add_sys_path(SIMMTM_ROOT)
    from network1000 import TFC, target_classifier
    from config1000 import Config

    configs = Config()
    model = TFC(configs, simmtm_arguments())
    classifier = target_classifier(configs)
    path = checkpoint or D / 'model' / f'fold{fold}.pt'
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
    if model_input.ndim != 3 or model_input.shape[1:] != (1, 1000):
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
        np.moveaxis(completed, 1, 2)[:, :1, :1000], dtype=np.float32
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
    targets = training.view(-1, 1000, 12)[:, :1000, 0]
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
    output = np.empty((len(masked), 1, 1000), dtype=np.float32)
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
        target = current[:, :1000, 0].copy()
        target_missing = ~np.isfinite(target)
        target[target_missing] = neighbor_mean[target_missing]
        if not np.isfinite(target).all():
            raise ValueError("KNN failed to complete the SimMTM input")
        output[start:stop, 0, :] = target
    return output


@torch.inference_mode()
def simmtm_saits_input(
    masked: np.ndarray, model: torch.nn.Module, device: torch.device
) -> np.ndarray:
    output = np.empty((len(masked), 1, 1000), dtype=np.float32)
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
        output[start:stop, 0, :] = normalized[:, :1000, 0].cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("SAITS produced a non-finite SimMTM input")
    return output
