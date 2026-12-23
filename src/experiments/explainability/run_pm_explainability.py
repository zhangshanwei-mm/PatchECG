#!/usr/bin/env python3
"""Generate patch-level Gradient SHAP explanations for selected PM-ECG-ID signals.

All generated artifacts are written below --output-dir. The model definitions,
checkpoints, and PM-ECG-ID signal archives are read-only dependencies.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import re
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.patches as patches_lib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


ROOT = paths.ARCHIVE
DEFAULT_OUTPUT_DIR = paths.OUTPUT / "explainability/pm"
DEFAULT_DATA_CSV = paths.PM_CSV
DEFAULT_CHECKPOINT = ROOT / "ours/src/model/sub_4fold.pth"
DEFAULT_REFERENCE_SRC = paths.MODELS
DEFAULT_PM_EVALUATOR = Path(__file__).resolve().with_name("evaluate_pmcardio.py")

TARGET_LABELS = ("NORM", "LVH", "STTC", "IMI", "CRBBB")
LEAD_NAMES = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)
PATCH_LENGTH = 64
PATCHES_PER_LEAD = 15
MODEL_SIGNAL_LENGTH = PATCH_LENGTH * PATCHES_PER_LEAD
EMBEDDING_DIM = 768


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select PM signals and generate Gradient SHAP patch-score figures."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_CSV)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--reference-src", type=Path, default=DEFAULT_REFERENCE_SRC)
    parser.add_argument("--pm-evaluator", type=Path, default=DEFAULT_PM_EVALUATOR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples-per-label", type=int, default=20)
    parser.add_argument("--prediction-batch-size", type=int, default=16)
    parser.add_argument("--encoding-batch-size", type=int, default=8)
    parser.add_argument("--shap-batch-size", type=int, default=16)
    parser.add_argument("--shap-nsamples", type=int, default=200)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--force-shap", action="store_true")
    return parser.parse_args()


def setup_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("pm_explainability")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "run.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def load_module(module_path: Path, name: str):
    if not module_path.is_file():
        raise FileNotFoundError(module_path)
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_device(requested: str) -> torch.device:
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested but CUDA is unavailable")
    return device


def sha256sum(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: object) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text)
    return text.strip("-_") or "unknown"


def select_cases(
    records: pd.DataFrame,
    labels: np.ndarray,
    scores: np.ndarray,
    label_names: Sequence[str],
    label_to_index: Dict[str, int],
    samples_per_label: int,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Select target-isolated positives, balancing source ECGs by round robin."""
    target_indices = {label: label_to_index[label] for label in label_names}
    used_record_indices = set()
    selections: List[Dict[str, object]] = []
    candidate_counts: Dict[str, int] = {}

    for target_label in label_names:
        target_index = target_indices[target_label]
        other_target_indices = [
            index for label, index in target_indices.items() if label != target_label
        ]
        candidate_indices = [
            row_index
            for row_index in range(len(records))
            if labels[row_index, target_index] > 0.5
            and not np.any(labels[row_index, other_target_indices] > 0.5)
            and row_index not in used_record_indices
        ]
        candidate_counts[target_label] = len(candidate_indices)
        if len(candidate_indices) < samples_per_label:
            raise RuntimeError(
                f"{target_label}: only {len(candidate_indices)} target-isolated positives; "
                f"need {samples_per_label}"
            )

        by_source: Dict[str, List[int]] = defaultdict(list)
        for row_index in candidate_indices:
            source_id = str(records.iloc[row_index]["ptb_ecg_id"])
            by_source[source_id].append(row_index)
        for source_id, source_rows in by_source.items():
            source_rows.sort(
                key=lambda index: (
                    -float(scores[index, target_index]),
                    str(records.iloc[index]["signal_key"]),
                )
            )
        ordered_sources = sorted(
            by_source,
            key=lambda source_id: (
                -float(scores[by_source[source_id][0], target_index]),
                source_id,
            ),
        )

        chosen: List[int] = []
        depth = 0
        while len(chosen) < samples_per_label:
            made_progress = False
            for source_id in ordered_sources:
                source_rows = by_source[source_id]
                if depth < len(source_rows):
                    chosen.append(source_rows[depth])
                    made_progress = True
                    if len(chosen) == samples_per_label:
                        break
            if not made_progress:
                break
            depth += 1
        if len(chosen) != samples_per_label:
            raise RuntimeError(
                f"{target_label}: round-robin selection produced {len(chosen)} samples"
            )

        for rank, row_index in enumerate(chosen, start=1):
            if row_index in used_record_indices:
                raise AssertionError(f"Duplicate selected record index: {row_index}")
            used_record_indices.add(row_index)
            selections.append(
                {
                    "target_label": target_label,
                    "target_label_index": target_index,
                    "selection_rank": rank,
                    "record_index": row_index,
                }
            )

    expected = len(label_names) * samples_per_label
    if len(selections) != expected or len(used_record_indices) != expected:
        raise AssertionError("Selection count or uniqueness check failed")
    return selections, candidate_counts


def encode_selected_patches(
    selected_patches: np.ndarray,
    patch_encoder: nn.Module,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(selected_patches)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    encoded_batches: List[np.ndarray] = []
    with torch.inference_mode():
        for (input_x,) in tqdm(loader, desc="Encoding selected PM patches"):
            input_x = input_x.to(device, non_blocking=True)
            missing_values = torch.isnan(input_x)
            missing_patches = missing_values.any(dim=-1)
            mask_channel = (~missing_values).to(dtype=input_x.dtype)
            signal_channel = torch.nan_to_num(input_x, nan=0.0)

            batch, channels, number_of_patches, patch_length = signal_channel.shape
            flat_signal = signal_channel.reshape(-1, patch_length)
            flat_mask = mask_channel.reshape(-1, patch_length)
            encoder_input = torch.stack((flat_signal, flat_mask), dim=1)
            encoded = patch_encoder(encoder_input).reshape(
                batch, channels, number_of_patches, EMBEDDING_DIM
            )
            encoded = encoded.masked_fill(missing_patches.unsqueeze(-1), 0.0)
            encoded_batches.append(encoded.cpu().numpy().astype(np.float32, copy=False))
    result = np.concatenate(encoded_batches, axis=0)
    expected_shape = (
        len(selected_patches), 12, PATCHES_PER_LEAD, EMBEDDING_DIM
    )
    if result.shape != expected_shape:
        raise AssertionError(f"Unexpected selected embedding shape: {result.shape}")
    return result


class TargetClassModel(nn.Module):
    def __init__(self, classifier: nn.Module, class_index: int):
        super().__init__()
        self.classifier = classifier
        self.class_index = int(class_index)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(inputs)
        return logits[:, self.class_index : self.class_index + 1]


def normalize_shap_result(values: object, expected_samples: int) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"Expected one SHAP output, received {len(values)}")
        values = values[0]
    array = np.asarray(values)
    if array.ndim == 5 and array.shape[-1] == 1:
        array = array[..., 0]
    expected_shape = (expected_samples, 12, PATCHES_PER_LEAD, EMBEDDING_DIM)
    if array.shape != expected_shape:
        raise ValueError(
            f"Unexpected SHAP value shape {array.shape}; expected {expected_shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("SHAP values contain NaN or infinite values")
    return array.astype(np.float32, copy=False)


def compute_or_load_shap(
    label: str,
    label_index: int,
    group_embeddings: np.ndarray,
    background_embeddings: np.ndarray,
    signal_keys: Sequence[str],
    classifier: nn.Module,
    device: torch.device,
    score_path: Path,
    nsamples: int,
    batch_size: int,
    seed: int,
    force: bool,
    logger: logging.Logger,
) -> Tuple[np.ndarray, np.ndarray]:
    if score_path.is_file() and not force:
        with np.load(score_path, allow_pickle=False) as saved:
            saved_keys = saved["signal_keys"].astype(str).tolist()
            if saved_keys == list(signal_keys):
                shap_values = saved["shap_values"].astype(np.float32, copy=False)
                patch_scores = saved["patch_scores"].astype(np.float32, copy=False)
                logger.info("Reusing saved SHAP values for %s: %s", label, score_path)
                return shap_values, patch_scores
        logger.warning("Saved SHAP metadata mismatch for %s; recomputing", label)

    target_model = TargetClassModel(classifier, label_index).to(device).eval()
    background_tensor = torch.from_numpy(background_embeddings).to(device)
    group_tensor = torch.from_numpy(group_embeddings).to(device)
    logger.info(
        "Computing Gradient SHAP for %s: samples=%d, background=%d, nsamples=%d",
        label,
        len(group_embeddings),
        len(background_embeddings),
        nsamples,
    )
    start = time.time()
    explainer = shap.GradientExplainer(
        target_model,
        background_tensor,
        batch_size=batch_size,
    )
    values = explainer.shap_values(group_tensor, nsamples=nsamples, rseed=seed)
    shap_values = normalize_shap_result(values, len(group_embeddings))
    patch_scores = shap_values.sum(axis=-1, dtype=np.float64).astype(np.float32)
    np.savez_compressed(
        score_path,
        shap_values=shap_values,
        patch_scores=patch_scores,
        signal_keys=np.asarray(signal_keys, dtype="U"),
        target_label=np.asarray(label, dtype="U"),
        target_label_index=np.asarray(label_index, dtype=np.int64),
        shap_nsamples=np.asarray(nsamples, dtype=np.int64),
        background_size=np.asarray(len(background_embeddings), dtype=np.int64),
    )
    logger.info(
        "Completed %s SHAP in %.1f seconds; saved %s",
        label,
        time.time() - start,
        score_path,
    )
    del group_tensor, background_tensor, target_model, explainer, values
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return shap_values, patch_scores


def finite_limits(signal: np.ndarray) -> Tuple[float, float]:
    finite = signal[np.isfinite(signal)]
    if finite.size == 0:
        return -1.0, 1.0
    low = float(finite.min())
    high = float(finite.max())
    if high - low < 1e-8:
        pad = max(abs(high) * 0.05, 1.0)
        return low - pad, high + pad
    pad = 0.04 * (high - low)
    return low - pad, high + pad


def plot_signal(
    signal_12lead: np.ndarray,
    save_path: Path,
    title: str,
    dpi: int,
) -> None:
    if signal_12lead.shape != (12, MODEL_SIGNAL_LENGTH):
        raise ValueError(f"Unexpected signal shape: {signal_12lead.shape}")
    x = np.arange(MODEL_SIGNAL_LENGTH)
    figure, axes = plt.subplots(12, 1, figsize=(16, 18), sharex=True)
    for lead_index, axis in enumerate(axes):
        signal = signal_12lead[lead_index]
        axis.plot(x, signal, color="#1876b8", linewidth=0.9)
        for boundary in range(PATCH_LENGTH, MODEL_SIGNAL_LENGTH, PATCH_LENGTH):
            axis.axvline(boundary, color="0.65", linestyle="--", linewidth=0.45)
        axis.set_ylabel(LEAD_NAMES[lead_index], rotation=0, labelpad=28, fontsize=9)
        axis.set_yticks([])
        axis.set_xlim(0, MODEL_SIGNAL_LENGTH - 1)
        axis.set_ylim(*finite_limits(signal))
        axis.grid(True, axis="y", alpha=0.15, linewidth=0.4)
    axes[-1].set_xlabel("Time (samples at 100 Hz; dashed lines mark 64-sample patches)")
    figure.suptitle(title, fontsize=11, y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def normalize_patch_scores(patch_scores: np.ndarray) -> np.ndarray:
    minimum = float(np.min(patch_scores))
    maximum = float(np.max(patch_scores))
    if maximum - minimum < 1e-12:
        return np.full_like(patch_scores, 0.5, dtype=np.float32)
    return ((patch_scores - minimum) / (maximum - minimum)).astype(np.float32)


def plot_patch_scores(
    signal_12lead: np.ndarray,
    patch_scores: np.ndarray,
    save_path: Path,
    title: str,
    dpi: int,
) -> np.ndarray:
    if signal_12lead.shape != (12, MODEL_SIGNAL_LENGTH):
        raise ValueError(f"Unexpected signal shape: {signal_12lead.shape}")
    if patch_scores.shape != (12, PATCHES_PER_LEAD):
        raise ValueError(f"Unexpected patch-score shape: {patch_scores.shape}")

    normalized = normalize_patch_scores(patch_scores)
    colormap = cm.bwr
    color_norm = plt.Normalize(vmin=0.0, vmax=1.0)
    scalar_map = cm.ScalarMappable(cmap=colormap, norm=color_norm)
    scalar_map.set_array([])
    x = np.arange(MODEL_SIGNAL_LENGTH)
    figure, axes = plt.subplots(12, 1, figsize=(16, 18), sharex=True)

    for lead_index, axis in enumerate(axes):
        signal = signal_12lead[lead_index]
        y_min, y_max = finite_limits(signal)
        for patch_index in range(PATCHES_PER_LEAD):
            x_start = patch_index * PATCH_LENGTH
            score = float(normalized[lead_index, patch_index])
            raw_score = float(patch_scores[lead_index, patch_index])
            rectangle = patches_lib.Rectangle(
                (x_start, y_min),
                PATCH_LENGTH,
                y_max - y_min,
                linewidth=0,
                facecolor=colormap(color_norm(score)),
                alpha=0.80,
            )
            axis.add_patch(rectangle)
            axis.text(
                x_start + 2,
                y_max - 0.02 * (y_max - y_min),
                f"{raw_score:.1e}",
                va="top",
                fontsize=5.0,
                color="black",
            )
        axis.plot(x, signal, color="#1876b8", linewidth=0.9)
        for boundary in range(PATCH_LENGTH, MODEL_SIGNAL_LENGTH, PATCH_LENGTH):
            axis.axvline(boundary, color="0.55", linestyle="--", linewidth=0.45)
        axis.set_ylabel(LEAD_NAMES[lead_index], rotation=0, labelpad=28, fontsize=9)
        axis.set_yticks([])
        axis.set_xlim(0, MODEL_SIGNAL_LENGTH - 1)
        axis.set_ylim(y_min, y_max)
        axis.grid(True, axis="y", alpha=0.12, linewidth=0.4)

    axes[-1].set_xlabel("Time (samples at 100 Hz)")
    figure.suptitle(title, fontsize=11, y=0.995)
    figure.subplots_adjust(right=0.90, top=0.975, bottom=0.04, hspace=0.18)
    colorbar_axis = figure.add_axes((0.92, 0.10, 0.015, 0.78))
    figure.colorbar(
        scalar_map,
        cax=colorbar_axis,
        label="Normalized patch score within this signal",
    )
    figure.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return normalized


def build_source_image_map(data_csv: Path) -> Dict[str, List[str]]:
    raw = pd.read_csv(data_csv)
    raw = raw.sort_values(["signal_key", "image_page", "row_id"])
    result: Dict[str, List[str]] = {}
    for signal_key, group in raw.groupby("signal_key", sort=False):
        result[str(signal_key)] = group["image_file_path"].drop_duplicates().astype(str).tolist()
    return result


def write_readme(
    output_dir: Path,
    args: argparse.Namespace,
    checkpoint_hash: str,
    selection_frame: pd.DataFrame,
    candidate_counts: Dict[str, int],
    elapsed_seconds: float,
) -> None:
    summary_lines = []
    for label in TARGET_LABELS:
        subset = selection_frame[selection_frame["target_label"] == label]
        summary_lines.append(
            f"| {label} | {len(subset)} | {subset['ptb_ecg_id'].nunique()} | "
            f"{candidate_counts[label]} | {subset['target_probability_fold4'].mean():.4f} |"
        )
    text = f"""# PM-ECG-ID patch-level explainability results

## Overview

This directory contains patch-level Gradient SHAP explanations for 100 PM-ECG-ID
signals: 20 each for NORM, LVH, STTC, IMI, and CRBBB. Every selected signal has
one reconstructed signal figure and one corresponding patch-score figure.

Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}

## Model and data

- Data table: `{args.data_csv}`
- Model checkpoint: `{args.checkpoint}`
- Checkpoint SHA-256: `{checkpoint_hash}`
- Model: PatchECG fold 4, chosen because it has the best existing PM 20-class
  macro AUROC among the five saved folds (0.786737).
- Device: `{args.device}`
- Input: 12 leads at 100 Hz; the first 960 samples are divided into 15
  non-overlapping 64-sample patches per lead (180 patches per signal).

## Selection rule

1. A candidate must be ground-truth positive for its target label.
2. It must not contain any of the other four requested target labels. It may
   still have non-target co-labels; all labels are retained in `selected_cases.csv`.
3. Candidates are ranked by the fold-4 target probability and selected in a
   round-robin over source `ptb_ecg_id` values to maximize source-record diversity.
4. No `signal_key` is used more than once across the 100 selected signals.

| Target | Selected signals | Unique source ECGs | Eligible candidates | Mean fold-4 probability |
|---|---:|---:|---:|---:|
{os.linesep.join(summary_lines)}

## Explanation and visualization

The PatchEncoder first maps each signal patch to a 768-dimensional embedding.
For each target class, `shap.GradientExplainer` explains the corresponding
classifier logit using all 100 selected embeddings as the background set
(`nsamples={args.shap_nsamples}`). The 768 SHAP values of each patch are summed,
yielding one raw score for every lead/patch pair.

The patch-score figures use per-signal min-max normalization only for background
color (blue=lower relative score, red=higher relative score). The small text in
each patch is the signed raw SHAP sum in scientific notation. Therefore, colors
are comparable within a signal, not across different signals. Exact raw and
normalized scores are stored in `scores/patch_scores.csv`.

## Files

- `selected_cases.csv`: one row per selected signal, including target label,
  complete ground-truth labels, model probabilities, source identifiers, source
  image paths, and paired output paths.
- `label_summary.csv`: selection counts by target label.
- `signals/<LABEL>/`: reconstructed 12-lead signal figures.
- `shap/<LABEL>/`: corresponding patch-score figures.
- `scores/patch_scores.csv`: long-form table with all patch scores.
- `scores/shap_values_<LABEL>.npz`: raw 768-dimensional SHAP values and summed
  patch scores for the selected signals of each target class.
- `manifest.json`: parameters, versions, paths, and integrity metadata.
- `run.log`: execution log.

## Pairing convention

The `case_id` column is the canonical one-to-one key. The same `case_id` appears
in the signal and SHAP filenames, and both relative paths are recorded in
`selected_cases.csv`.

## Entry point and options

```bash
cd "{paths.PROJECT}"
python -B src/experiments/explainability/run_pm_explainability.py --help
```

Total runtime for this run: {elapsed_seconds / 60.0:.2f} minutes.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    start_time = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    code_dir = output_dir / "code"
    scores_dir = output_dir / "scores"
    signals_dir = output_dir / "signals"
    shap_dir = output_dir / "shap"
    for directory in (code_dir, scores_dir, signals_dir, shap_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for label in TARGET_LABELS:
        (signals_dir / label).mkdir(parents=True, exist_ok=True)
        (shap_dir / label).mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_dir)
    logger.info("Output directory: %s", output_dir)
    logger.info("Targets: %s", list(TARGET_LABELS))
    logger.info("Random seed: %d", args.seed)

    if args.samples_per_label != 20:
        logger.warning("samples-per-label is %d, not the requested 20", args.samples_per_label)
    for required_path in (
        args.data_csv,
        args.checkpoint,
        args.reference_src,
        args.pm_evaluator,
    ):
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    device = resolve_device(args.device)
    if device.type == "cuda":
        logger.info("Device: %s (%s)", device, torch.cuda.get_device_name(device))
    else:
        logger.info("Device: %s", device)

    pm_eval = load_module(args.pm_evaluator, "pm_evaluator_for_explainability")
    records, all_patches, all_labels = pm_eval.prepare_external_dataset(args.data_csv)
    logger.info("Loaded PM signals: records=%d patches=%s labels=%s", len(records), all_patches.shape, all_labels.shape)

    patch_encoder, classifier = pm_eval.build_models(
        args.checkpoint, device, args.reference_src
    )
    all_scores = pm_eval.predict_probabilities(
        all_patches,
        patch_encoder,
        classifier,
        device,
        args.prediction_batch_size,
        0,
        4,
    )
    logger.info("Computed fold-4 probabilities: %s", all_scores.shape)

    selections, candidate_counts = select_cases(
        records,
        all_labels,
        all_scores,
        TARGET_LABELS,
        pm_eval.LABEL_TO_INDEX,
        args.samples_per_label,
    )
    selected_indices = [int(item["record_index"]) for item in selections]
    selected_patches = np.ascontiguousarray(all_patches[selected_indices])
    selected_embeddings = encode_selected_patches(
        selected_patches,
        patch_encoder,
        device,
        args.encoding_batch_size,
    )
    logger.info("Selected embeddings: %s", selected_embeddings.shape)

    source_image_map = build_source_image_map(args.data_csv)
    selected_rows: List[Dict[str, object]] = []
    patch_rows: List[Dict[str, object]] = []

    selection_positions_by_label: Dict[str, List[int]] = {
        label: [
            position
            for position, selection in enumerate(selections)
            if selection["target_label"] == label
        ]
        for label in TARGET_LABELS
    }

    for label_number, target_label in enumerate(TARGET_LABELS):
        positions = selection_positions_by_label[target_label]
        target_index = pm_eval.LABEL_TO_INDEX[target_label]
        group_embeddings = selected_embeddings[positions]
        signal_keys = [str(records.iloc[selected_indices[pos]]["signal_key"]) for pos in positions]
        score_path = scores_dir / f"shap_values_{target_label}.npz"
        shap_values, group_patch_scores = compute_or_load_shap(
            target_label,
            target_index,
            group_embeddings,
            selected_embeddings,
            signal_keys,
            classifier,
            device,
            score_path,
            args.shap_nsamples,
            args.shap_batch_size,
            args.seed + label_number,
            args.force_shap,
            logger,
        )

        for group_offset, selection_position in enumerate(positions):
            selection = selections[selection_position]
            record_index = selected_indices[selection_position]
            record = records.iloc[record_index]
            signal_key = str(record["signal_key"])
            rank = int(selection["selection_rank"])
            case_id = f"{target_label}_{rank:02d}_{safe_name(signal_key)}"
            signal_relpath = Path("signals") / target_label / f"{case_id}_signal.png"
            shap_relpath = Path("shap") / target_label / f"{case_id}_patch_scores.png"
            signal_path = output_dir / signal_relpath
            shap_path = output_dir / shap_relpath

            label_vector = all_labels[record_index]
            full_labels = [
                pm_eval.LABELS[index]
                for index, value in enumerate(label_vector)
                if value > 0.5
            ]
            probability = float(all_scores[record_index, target_index])
            title = (
                f"PM-ECG-ID | target={target_label} | signal={signal_key} | "
                f"labels={','.join(full_labels)} | fold-4 p={probability:.4f}"
            )
            signal_12lead = selected_patches[selection_position].reshape(
                12, MODEL_SIGNAL_LENGTH
            )
            patch_scores = group_patch_scores[group_offset]
            plot_signal(signal_12lead, signal_path, title, args.dpi)
            normalized_scores = plot_patch_scores(
                signal_12lead, patch_scores, shap_path, title, args.dpi
            )

            absolute_scores = np.abs(patch_scores)
            top_flat = int(np.argmax(absolute_scores))
            top_lead_index, top_patch_index = np.unravel_index(
                top_flat, patch_scores.shape
            )
            row: Dict[str, object] = {
                "case_id": case_id,
                "target_label": target_label,
                "target_label_index": target_index,
                "selection_rank": rank,
                "record_index": record_index,
                "signal_key": signal_key,
                "ptb_ecg_id": record["ptb_ecg_id"],
                "pmcardio_ecg_id": record["pmcardio_ecg_id"],
                "ecg_format": record["ecg_format"],
                "ecg_number_of_pages": int(record["ecg_number_of_pages"]),
                "ecg_number_of_rhythm_leads": int(record["ecg_number_of_rhythm_leads"]),
                "diagnostic_labels": "|".join(full_labels),
                "diagnostic_labels_json": json.dumps(full_labels, ensure_ascii=False),
                "target_probability_fold4": probability,
                "source_image_paths_json": json.dumps(
                    source_image_map.get(signal_key, []), ensure_ascii=False
                ),
                "signal_plot": signal_relpath.as_posix(),
                "shap_plot": shap_relpath.as_posix(),
                "raw_shap_npz": (Path("scores") / score_path.name).as_posix(),
                "patch_score_min": float(patch_scores.min()),
                "patch_score_max": float(patch_scores.max()),
                "patch_score_mean": float(patch_scores.mean()),
                "patch_score_abs_mean": float(absolute_scores.mean()),
                "top_abs_patch_lead": LEAD_NAMES[top_lead_index],
                "top_abs_patch_index": int(top_patch_index + 1),
                "top_abs_patch_start_sample": int(top_patch_index * PATCH_LENGTH),
                "top_abs_patch_end_sample": int((top_patch_index + 1) * PATCH_LENGTH),
                "top_abs_patch_raw_score": float(
                    patch_scores[top_lead_index, top_patch_index]
                ),
            }
            for probability_label in TARGET_LABELS:
                row[f"prob_{probability_label}_fold4"] = float(
                    all_scores[
                        record_index,
                        pm_eval.LABEL_TO_INDEX[probability_label],
                    ]
                )
            selected_rows.append(row)

            for lead_index, lead_name in enumerate(LEAD_NAMES):
                for patch_index in range(PATCHES_PER_LEAD):
                    start_sample = patch_index * PATCH_LENGTH
                    end_sample = (patch_index + 1) * PATCH_LENGTH
                    patch_rows.append(
                        {
                            "case_id": case_id,
                            "target_label": target_label,
                            "selection_rank": rank,
                            "signal_key": signal_key,
                            "ptb_ecg_id": record["ptb_ecg_id"],
                            "lead_index": lead_index,
                            "lead": lead_name,
                            "patch_index": patch_index + 1,
                            "global_patch_index": lead_index * PATCHES_PER_LEAD + patch_index + 1,
                            "start_sample": start_sample,
                            "end_sample_exclusive": end_sample,
                            "start_second": start_sample / 100.0,
                            "end_second": end_sample / 100.0,
                            "raw_shap_score": float(patch_scores[lead_index, patch_index]),
                            "normalized_score_within_signal": float(
                                normalized_scores[lead_index, patch_index]
                            ),
                        }
                    )
        del shap_values, group_patch_scores

    selection_frame = pd.DataFrame(selected_rows).sort_values(
        ["target_label_index", "selection_rank"]
    )
    patch_frame = pd.DataFrame(patch_rows).sort_values(
        ["target_label", "selection_rank", "global_patch_index"]
    )
    if len(selection_frame) != len(TARGET_LABELS) * args.samples_per_label:
        raise AssertionError(f"Unexpected selected_cases row count: {len(selection_frame)}")
    if selection_frame["case_id"].nunique() != len(selection_frame):
        raise AssertionError("case_id values are not unique")
    expected_patch_rows = len(selection_frame) * 12 * PATCHES_PER_LEAD
    if len(patch_frame) != expected_patch_rows:
        raise AssertionError(f"Unexpected patch score row count: {len(patch_frame)}")
    missing_outputs = [
        relative_path
        for column in ("signal_plot", "shap_plot")
        for relative_path in selection_frame[column]
        if not (output_dir / relative_path).is_file()
    ]
    if missing_outputs:
        raise FileNotFoundError(f"Missing paired image outputs: {missing_outputs[:5]}")

    selection_frame.to_csv(
        output_dir / "selected_cases.csv", index=False, float_format="%.8g"
    )
    patch_frame.to_csv(
        scores_dir / "patch_scores.csv", index=False, float_format="%.9g"
    )
    summary_frame = (
        selection_frame.groupby("target_label", sort=False)
        .agg(
            selected_signals=("case_id", "size"),
            unique_source_ecgs=("ptb_ecg_id", "nunique"),
            mean_target_probability=("target_probability_fold4", "mean"),
            min_target_probability=("target_probability_fold4", "min"),
            max_target_probability=("target_probability_fold4", "max"),
        )
        .reset_index()
    )
    summary_frame["eligible_target_isolated_candidates"] = summary_frame[
        "target_label"
    ].map(candidate_counts)
    summary_frame.to_csv(
        output_dir / "label_summary.csv", index=False, float_format="%.8g"
    )

    checkpoint_hash = sha256sum(args.checkpoint)
    elapsed = time.time() - start_time
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "data_csv": str(args.data_csv),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "target_labels": list(TARGET_LABELS),
        "samples_per_label": args.samples_per_label,
        "total_selected_signals": len(selection_frame),
        "total_signal_figures": len(selection_frame),
        "total_shap_figures": len(selection_frame),
        "total_patch_scores": len(patch_frame),
        "patch_length": PATCH_LENGTH,
        "patches_per_lead": PATCHES_PER_LEAD,
        "shap_background_size": len(selection_frame),
        "shap_nsamples": args.shap_nsamples,
        "seed": args.seed,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "shap": shap.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "elapsed_seconds": elapsed,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_readme(
        output_dir,
        args,
        checkpoint_hash,
        selection_frame,
        candidate_counts,
        elapsed,
    )

    logger.info("Completed PM explainability run in %.2f minutes", elapsed / 60.0)
    logger.info("Selected cases: %s", output_dir / "selected_cases.csv")
    logger.info("Patch scores: %s", scores_dir / "patch_scores.csv")
    logger.info("Signal figures: %d", len(selection_frame))
    logger.info("SHAP figures: %d", len(selection_frame))


if __name__ == "__main__":
    main()
