#!/usr/bin/env python3
"""Shared constants and deterministic utilities for correlated-missingness tests."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import hashlib
import json
import os
import random
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


CODE_ROOT = Path(__file__).resolve().parent
RESULT_ROOT = paths.OUTPUT / "missingness/result"
CODE_TEMP = paths.OUTPUT / "missingness/temp"
RESULT_TEMP = RESULT_ROOT / "temp"

CACHE_ROOT = paths.CACHE
SIGNALS_PATH = CACHE_ROOT / "signals.npy"
LABELS_PATH = CACHE_ROOT / "diagnostic_labels.npy"
FOLDS_PATH = CACHE_ROOT / "strat_folds.npy"
ECG_IDS_PATH = CACHE_ROOT / "ecg_ids.npy"

OURS_ROOT = paths.CHECKPOINTS
OURS_SOURCE = paths.MODELS
FOUNDER_SOURCE = paths.MODELS / "ecgfounder/PatchEncoder/src"
SIMMTM_ROOT = paths.BASELINE / "SimMTM-main/SimMTM_Classification"
MEDFORMER_ROOT = paths.BASELINE / "Medformer-main"
TIMEXER_ROOT = paths.BASELINE / "TimeXer-main"
SAITS_ROOT = paths.BASELINE / "SAITS-main"
SAITS_CHECKPOINT = paths.env("SAITS", paths.BASELINE_MODELS / "SAITS-main" / (
    "NIPS_results/ptb_SAITS_base/models/2025-02-05_T18:51:50/"
    "model_trainStep_2555_valStep_365_imputationMAE_0.0149"
))
BRITS_ROOT = paths.BASELINE / "brits"
GRUD_ROOT = paths.BASELINE / "grud"

LABELS: Tuple[str, ...] = (
    "NORM", "LAFB/LPFB", "IRBBB", "ILBBB", "CLBBB", "CRBBB",
    "_AVB", "IVCD", "WPW", "LVH", "RVH", "LAO/LAE", "RAO/RAE",
    "SEHYP", "AMI", "IMI", "LMI", "PMI", "ISCA", "ISCI", "ISC_",
    "STTC", "NST_",
)
LEADS: Tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)
MODEL_NAMES: Tuple[str, ...] = (
    "our-Projection",
    "our-Net1D",
    "our-ECGFounder",
    "SimMTM",
    "SimMTM-KNN",
    "SimMTM-SAITS",
    "Medformer",
    "TimeXer",
    "BRITS",
    "GRU-D",
)
MODEL_SLUGS: Mapping[str, str] = {
    "our-Projection": "our_projection",
    "our-Net1D": "our_net1d",
    "our-ECGFounder": "our_ecgfounder",
    "SimMTM": "simmtm",
    "SimMTM-KNN": "simmtm_knn",
    "SimMTM-SAITS": "simmtm_saits",
    "Medformer": "medformer",
    "TimeXer": "timexer",
    "BRITS": "brits",
    "GRU-D": "grud",
}
FOLD_SPLITS: Mapping[int, Tuple[int, int]] = {
    1: (1, 2),
    2: (3, 4),
    3: (5, 6),
    4: (7, 8),
    5: (9, 10),
}
EXPECTED_COUNTS: Mapping[int, Tuple[int, int, int]] = {
    1: (17111, 2139, 2138),
    2: (17108, 2150, 2130),
    3: (17124, 2135, 2129),
    4: (17125, 2134, 2129),
    5: (17084, 2146, 2158),
}
SPATIAL_CONDITIONS: Tuple[int, ...] = tuple(range(10, 81, 10))
LEAD_CONDITIONS: Tuple[int, ...] = tuple(range(1, 12))
MASK_SEED = 20260929


def ensure_allowed_directories() -> None:
    """Create only directories below the two user-authorized roots."""
    for path in (
        CODE_TEMP,
        CODE_TEMP / "checkpoints",
        CODE_TEMP / "logs",
        RESULT_TEMP,
        RESULT_TEMP / "raw",
    ):
        path.mkdir(parents=True, exist_ok=True)


def assert_allowed_write(path: Path) -> Path:
    resolved = Path(path).resolve()
    allowed = (CODE_TEMP.resolve(), RESULT_ROOT.resolve())
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise ValueError(f"Refusing write outside authorized roots: {resolved}")
    return resolved


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_cache(mmap_mode: str = "r") -> Dict[str, np.ndarray]:
    paths = (SIGNALS_PATH, LABELS_PATH, FOLDS_PATH, ECG_IDS_PATH)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing PTB-XL cache files: {missing}")
    arrays = {
        "signals": np.load(SIGNALS_PATH, mmap_mode=mmap_mode),
        "labels": np.load(LABELS_PATH, mmap_mode=mmap_mode),
        "folds": np.load(FOLDS_PATH, mmap_mode=mmap_mode),
        "ecg_ids": np.load(ECG_IDS_PATH, mmap_mode=mmap_mode),
    }
    if arrays["signals"].shape != (21799, 1000, 12):
        raise ValueError(f"Unexpected signal cache shape: {arrays['signals'].shape}")
    if arrays["labels"].shape != (21799, 23):
        raise ValueError(f"Unexpected label cache shape: {arrays['labels'].shape}")
    return arrays


def split_indices(
    labels: np.ndarray, strat_folds: np.ndarray, fold: int
) -> Dict[str, np.ndarray]:
    if fold not in FOLD_SPLITS:
        raise ValueError(f"fold must be 1..5, got {fold}")
    validation_fold, test_fold = FOLD_SPLITS[fold]
    eligible = np.asarray(labels).sum(axis=1) > 0
    folds = np.asarray(strat_folds)
    train = np.flatnonzero(eligible & ~np.isin(folds, (validation_fold, test_fold)))
    validation = np.flatnonzero(eligible & (folds == validation_fold))
    test = np.flatnonzero(eligible & (folds == test_fold))
    counts = (len(train), len(validation), len(test))
    if counts != EXPECTED_COUNTS[fold]:
        raise ValueError(
            f"Fold {fold} split mismatch: observed={counts}, "
            f"expected={EXPECTED_COUNTS[fold]}"
        )
    return {"train": train, "validation": validation, "test": test}


def normalize_observed_numpy(signals: np.ndarray) -> np.ndarray:
    values = np.asarray(signals, dtype=np.float32)
    means = np.nanmean(values, axis=(1, 2), keepdims=True)
    stds = np.nanstd(values, axis=(1, 2), keepdims=True)
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError("Observed-value normalization received an empty record")
    if np.any(stds <= 1e-8):
        raise ValueError("Observed-value normalization received a constant record")
    return ((values - means) / stds).astype(np.float32, copy=False)


def normalize_observed_torch(signals: torch.Tensor) -> torch.Tensor:
    observed = torch.isfinite(signals)
    counts = observed.sum(dim=(1, 2), keepdim=True).clamp_min(1)
    filled = torch.nan_to_num(signals, nan=0.0, posinf=0.0, neginf=0.0)
    means = filled.sum(dim=(1, 2), keepdim=True) / counts
    centered = torch.where(observed, signals - means, torch.zeros_like(signals))
    variances = centered.square().sum(dim=(1, 2), keepdim=True) / counts
    stds = variances.sqrt().clamp_min(1e-6)
    return (centered / stds).masked_fill(~observed, float("nan"))


def _sample_rng(experiment_code: int, condition: int, source_index: int):
    seed = np.random.SeedSequence(
        [MASK_SEED, int(experiment_code), int(condition), int(source_index)]
    )
    return np.random.default_rng(seed)


def apply_spatial_blackout(
    signals: np.ndarray, source_indices: Sequence[int], ratio_percent: int
) -> Tuple[np.ndarray, Dict[str, object]]:
    if ratio_percent not in SPATIAL_CONDITIONS:
        raise ValueError(f"Unsupported blackout ratio: {ratio_percent}")
    output = np.array(signals, dtype=np.float32, copy=True)
    if output.shape[1:] != (1000, 12):
        raise ValueError(f"Expected [N,1000,12], got {output.shape}")
    target = int(round(ratio_percent / 100.0 * 1000 * 12))
    heights = [
        height
        for height in range(2, 13)
        if target % height == 0 and target // height <= 1000
    ]
    if not heights:
        raise RuntimeError(f"No exact rectangle for {ratio_percent}%")
    selected_heights: List[int] = []
    selected_widths: List[int] = []
    for row, source_index in enumerate(np.asarray(source_indices, dtype=np.int64)):
        rng = _sample_rng(1, ratio_percent, int(source_index))
        height = int(rng.choice(heights))
        width = target // height
        lead_start = int(rng.integers(0, 12 - height + 1))
        time_start = int(rng.integers(0, 1000 - width + 1))
        output[
            row,
            time_start : time_start + width,
            lead_start : lead_start + height,
        ] = np.nan
        selected_heights.append(height)
        selected_widths.append(width)
    missing = ~np.isfinite(output)
    per_record = missing.sum(axis=(1, 2))
    if not np.all(per_record == target):
        raise AssertionError("Spatial blackout did not achieve the exact target area")
    metadata = {
        "condition": ratio_percent,
        "condition_label": f"{ratio_percent}%",
        "target_missing_cells_per_record": target,
        "realized_missing_fraction": float(missing.mean()),
        "rectangle_height_leads_min": int(min(selected_heights)),
        "rectangle_height_leads_max": int(max(selected_heights)),
        "rectangle_width_samples_min": int(min(selected_widths)),
        "rectangle_width_samples_max": int(max(selected_widths)),
        "mask_sha256": hashlib.sha256(np.packbits(missing).tobytes()).hexdigest(),
    }
    return output, metadata


def apply_whole_lead_missing(
    signals: np.ndarray, source_indices: Sequence[int], missing_leads: int
) -> Tuple[np.ndarray, Dict[str, object]]:
    if missing_leads not in LEAD_CONDITIONS:
        raise ValueError(f"Unsupported missing-lead count: {missing_leads}")
    output = np.array(signals, dtype=np.float32, copy=True)
    if output.shape[1:] != (1000, 12):
        raise ValueError(f"Expected [N,1000,12], got {output.shape}")
    lead_counts = np.zeros(12, dtype=np.int64)
    for row, source_index in enumerate(np.asarray(source_indices, dtype=np.int64)):
        rng = _sample_rng(2, missing_leads, int(source_index))
        selected = np.sort(rng.choice(12, size=missing_leads, replace=False))
        output[row, :, selected] = np.nan
        lead_counts[selected] += 1
    missing = ~np.isfinite(output)
    expected = missing_leads * 1000
    if not np.all(missing.sum(axis=(1, 2)) == expected):
        raise AssertionError("Whole-lead masking produced an incorrect missing count")
    metadata = {
        "condition": missing_leads,
        "condition_label": str(missing_leads),
        "target_missing_cells_per_record": expected,
        "realized_missing_fraction": float(missing.mean()),
        "missing_selection_counts_by_lead": {
            lead: int(count) for lead, count in zip(LEADS, lead_counts)
        },
        "mask_sha256": hashlib.sha256(np.packbits(missing).tobytes()).hexdigest(),
    }
    return output, metadata


def make_masked_condition(
    base_signals: np.ndarray,
    source_indices: Sequence[int],
    experiment: str,
    condition: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    if experiment == "spatial_blackout":
        return apply_spatial_blackout(base_signals, source_indices, condition)
    if experiment == "whole_lead_missing":
        return apply_whole_lead_missing(base_signals, source_indices, condition)
    raise ValueError(f"Unknown experiment: {experiment}")


def experiment_conditions(experiment: str) -> Tuple[int, ...]:
    if experiment == "spatial_blackout":
        return SPATIAL_CONDITIONS
    if experiment == "whole_lead_missing":
        return LEAD_CONDITIONS
    raise ValueError(f"Unknown experiment: {experiment}")


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    if y_true.shape != y_score.shape or y_true.ndim != 2 or y_true.shape[1] != 23:
        raise ValueError(f"Invalid labels/scores: {y_true.shape}, {y_score.shape}")
    if not np.isfinite(y_score).all():
        raise ValueError("Predicted scores contain NaN or infinity")
    rows = []
    aucs = []
    for index, label in enumerate(LABELS):
        positives = int(y_true[:, index].sum())
        negatives = int(len(y_true) - positives)
        if positives == 0 or negatives == 0:
            value = None
        else:
            value = float(roc_auc_score(y_true[:, index], y_score[:, index]))
            aucs.append(value)
        rows.append(
            {
                "label_index": index,
                "label": label,
                "positive_samples": positives,
                "negative_samples": negatives,
                "auroc": value,
            }
        )
    if len(aucs) != 23:
        raise ValueError(f"Expected all 23 subclasses to be evaluable, got {len(aucs)}")
    return {
        "macro_auroc": float(np.mean(aucs)),
        "per_class": rows,
    }


def condition_output_paths(
    experiment: str, model_name: str, fold: int, condition: int
) -> Tuple[Path, Path]:
    slug = MODEL_SLUGS[model_name]
    directory = RESULT_TEMP / "raw" / experiment / slug / f"fold{fold}"
    json_path = directory / f"condition_{condition}.json"
    npz_path = directory / f"condition_{condition}_predictions.npz"
    return json_path, npz_path


def output_complete(
    experiment: str, model_name: str, fold: int, condition: int
) -> bool:
    json_path, npz_path = condition_output_paths(
        experiment, model_name, fold, condition
    )
    return json_path.is_file() and npz_path.is_file()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path = assert_allowed_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda value: (
                value.item() if isinstance(value, np.generic) else str(value)
            ),
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path = assert_allowed_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_condition_result(
    experiment: str,
    condition: int,
    model_name: str,
    fold: int,
    source_indices: np.ndarray,
    ecg_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    mask_metadata: Mapping[str, object],
    checkpoint_path: Path,
    extra: Mapping[str, object] | None = None,
) -> None:
    json_path, npz_path = condition_output_paths(
        experiment, model_name, fold, condition
    )
    metrics = compute_auroc(labels, scores)
    payload: Dict[str, object] = {
        "experiment": experiment,
        "condition": int(condition),
        "model": model_name,
        "fold": int(fold),
        "n_samples": int(len(labels)),
        "n_classes": 23,
        "checkpoint": str(checkpoint_path),
        "mask": dict(mask_metadata),
        **metrics,
    }
    if extra:
        payload["model_protocol"] = dict(extra)
    atomic_write_npz(
        npz_path,
        source_indices=np.asarray(source_indices, dtype=np.int64),
        ecg_ids=np.asarray(ecg_ids),
        labels=np.asarray(labels, dtype=np.float32),
        scores=np.asarray(scores, dtype=np.float32),
    )
    atomic_write_json(json_path, payload)


def checkpoint_path(model: str, fold: int) -> Path:
    if model in ("medformer", "timexer", "simmtm"):
        return CODE_TEMP / "checkpoints" / model / f"fold{fold}.pt"
    raise ValueError(model)


def add_sys_path(path: Path) -> None:
    text = str(path.resolve())
    if text not in sys.path:
        sys.path.insert(0, text)


def torch_delta(mask: torch.Tensor) -> torch.Tensor:
    """Compute BRITS/GRU-D time gaps for a Boolean [B,T,F] mask."""
    if mask.ndim != 3:
        raise ValueError(f"Expected [B,T,F] mask, got {tuple(mask.shape)}")
    batch, steps, features = mask.shape
    times = torch.arange(steps, device=mask.device, dtype=torch.long).view(1, steps, 1)
    times = times.expand(batch, steps, features)
    last_observed = torch.where(mask, times, torch.full_like(times, -1)).cummax(1).values
    deltas = torch.zeros(mask.shape, device=mask.device, dtype=torch.float32)
    if steps > 1:
        previous = last_observed[:, :-1, :]
        current = torch.arange(1, steps, device=mask.device, dtype=torch.long)
        current = current.view(1, steps - 1, 1).expand(batch, steps - 1, features)
        gap = torch.where(previous >= 0, current - previous, current)
        deltas[:, 1:, :] = gap.float()
    return deltas


def iter_batches(length: int, batch_size: int) -> Iterable[Tuple[int, int]]:
    for start in range(0, length, batch_size):
        yield start, min(length, start + batch_size)
