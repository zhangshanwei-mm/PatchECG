#!/usr/bin/env python3
"""Shared PTB-XL training and PM-ECG-ID external-evaluation utilities.

This module is intentionally self-contained.  It reads the original PTB-XL
records and the PM data described by data.csv; it never writes caches,
checkpoints, split files, or intermediate arrays.
"""

from __future__ import annotations

import ast
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb
from scipy.signal import resample, resample_poly
from sklearn.metrics import auc, roc_curve
from tqdm import tqdm


import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[5]
sys.path.append(str(_PROJECT / "src"))
import patchecg_paths as _paths

_ARCHIVE = _paths.ARCHIVE
_OUTPUT = _paths.OUTPUT / "baseline"
_PTBXL = _paths.PTBXL

DATA_CSV = _paths.PM_CSV
PTBXL_ROOT = _PTBXL
SAITS_ROOT = _PROJECT / "baseline/SAITS-main"
SAITS_CHECKPOINT = _paths.BASELINE_MODELS / "SAITS-main" / (
    "NIPS_results/ptb_SAITS_base/models/2025-02-05_T18:51:50/"
    "model_trainStep_2555_valStep_365_imputationMAE_0.0149"
)

FULL_LENGTH_IN = 5000
MODEL_LENGTH = 1000
SIMMTM_LENGTH = 178
LEAD_NAMES = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)
LABELS = (
    "NORM", "LAFB/LPFB", "IRBBB", "ILBBB", "CLBBB", "CRBBB",
    "_AVB", "IVCD", "WPW", "LVH", "RVH", "LAO/LAE", "RAO/RAE",
    "SEHYP", "AMI", "IMI", "LMI", "PMI", "ISCA", "ISCI", "ISC_",
    "STTC", "NST_",
)
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
EXCLUDED_LABELS = ("ILBBB", "SEHYP", "PMI")
EXCLUDED_INDICES = {LABEL_TO_INDEX[label] for label in EXCLUDED_LABELS}
EVALUATED_INDICES = tuple(
    index for index in range(len(LABELS)) if index not in EXCLUDED_INDICES
)
RHYTHM_LEAD_INDICES = {0: (), 1: (1,), 3: (1, 6, 10)}

# Eligible records after removing PTB-XL rows without a diagnostic subclass.
# These assertions protect the exact historical five-fold convention.
EXPECTED_SPLIT_COUNTS = {
    1: (17111, 2139, 2138),
    2: (17108, 2150, 2130),
    3: (17124, 2135, 2129),
    4: (17125, 2134, 2129),
    5: (17084, 2146, 2158),
}


class MultiLabelFocalLoss(nn.Module):
    """Focal BCE used in the original baseline training code."""

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        return (self.alpha * (1.0 - pt).pow(self.gamma) * bce).mean()


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested, but CUDA is unavailable")
    return device


def _diagnostic_labels(
    scp_codes: Dict[str, float], statements: pd.DataFrame
) -> List[str]:
    labels = {
        str(statements.at[code, "diagnostic_subclass"])
        for code in scp_codes
        if code in statements.index
        and pd.notna(statements.at[code, "diagnostic_subclass"])
    }
    return sorted(labels)


def encode_label_lists(label_lists: Sequence[Sequence[str]]) -> np.ndarray:
    output = np.zeros((len(label_lists), len(LABELS)), dtype=np.float32)
    for row_index, labels in enumerate(label_lists):
        unknown = sorted(set(labels) - set(LABEL_TO_INDEX))
        if unknown:
            raise ValueError(f"Unknown PTB-XL diagnostic subclasses: {unknown}")
        for label in labels:
            output[row_index, LABEL_TO_INDEX[label]] = 1.0
    return output


def load_ptbxl_fold(
    root: Path,
    fold: int,
    load_limit: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the 8 training folds and one validation fold for model fold 1..5.

    The internal test fold (2*fold) remains held out.  Records without one of
    the 23 diagnostic subclasses are removed exactly as in the source code.
    """
    root = Path(root)
    if fold not in EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"fold must be 1..5, got {fold}")
    database_path = root / "ptbxl_database.csv"
    statements_path = root / "scp_statements.csv"
    if not database_path.is_file() or not statements_path.is_file():
        raise FileNotFoundError(f"PTB-XL metadata not found below {root}")

    metadata = pd.read_csv(database_path, index_col="ecg_id")
    metadata["scp_codes"] = metadata["scp_codes"].apply(ast.literal_eval)
    statements = pd.read_csv(statements_path, index_col=0)
    statements = statements[statements["diagnostic"] == 1]
    metadata["diagnostic_labels"] = metadata["scp_codes"].apply(
        lambda codes: _diagnostic_labels(codes, statements)
    )
    eligible = metadata[metadata["diagnostic_labels"].map(bool)].copy()
    if len(eligible) != 21388:
        raise ValueError(f"Expected 21,388 eligible PTB-XL records, found {len(eligible)}")

    validation_fold = 2 * fold - 1
    test_fold = 2 * fold
    train_mask = ~eligible["strat_fold"].isin((validation_fold, test_fold))
    validation_mask = eligible["strat_fold"].eq(validation_fold)
    test_mask = eligible["strat_fold"].eq(test_fold)
    counts = (int(train_mask.sum()), int(validation_mask.sum()), int(test_mask.sum()))
    if counts != EXPECTED_SPLIT_COUNTS[fold]:
        raise ValueError(
            f"Unexpected fold {fold} counts {counts}; expected {EXPECTED_SPLIT_COUNTS[fold]}"
        )

    train_frame = eligible.loc[train_mask]
    validation_frame = eligible.loc[validation_mask]
    if load_limit is not None:
        if load_limit <= 0:
            raise ValueError("load_limit must be positive")
        train_frame = train_frame.iloc[:load_limit]
        validation_frame = validation_frame.iloc[:load_limit]

    def load_frame(frame: pd.DataFrame, description: str) -> Tuple[np.ndarray, np.ndarray]:
        signals: List[np.ndarray] = []
        for filename in tqdm(
            frame["filename_lr"], desc=description, mininterval=30.0, miniters=1000
        ):
            signal, _ = wfdb.rdsamp(str(root / filename))
            signal = np.asarray(signal, dtype=np.float32)
            if signal.shape != (MODEL_LENGTH, 12) or not np.isfinite(signal).all():
                raise ValueError(f"Invalid PTB-XL signal {filename}: {signal.shape}")
            signals.append(signal)
        values = np.stack(signals).astype(np.float32, copy=False)
        labels = encode_label_lists(frame["diagnostic_labels"].tolist())
        return values, labels

    x_train, y_train = load_frame(train_frame, f"PTB-XL fold {fold} train")
    x_validation, y_validation = load_frame(
        validation_frame, f"PTB-XL fold {fold} validation"
    )
    print(
        f"fold {fold}: train={len(x_train)}, validation={len(x_validation)}, "
        f"held-out internal test={counts[2]}"
    )
    return x_train, y_train, x_validation, y_validation


def validate_and_select_signal_rows(data: pd.DataFrame) -> pd.DataFrame:
    required = {
        "row_id", "ptb_ecg_id", "signal_file_path", "signal_key",
        "rhythm_signal_file_path", "rhythm_signal_key", "ecg_format",
        "ecg_number_of_pages", "ecg_number_of_rhythm_leads",
        "diagnostic_labels_json",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise KeyError(f"Missing required data.csv columns: {missing}")
    constant_columns = [
        "ptb_ecg_id", "signal_file_path", "rhythm_signal_file_path",
        "rhythm_signal_key", "ecg_format", "ecg_number_of_pages",
        "ecg_number_of_rhythm_leads", "diagnostic_labels_json",
    ]
    grouped = data.groupby("signal_key", sort=False)[constant_columns].nunique(dropna=False)
    conflicts = grouped.gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError(
            "Inconsistent metadata for signal_key values: "
            f"{conflicts[conflicts].index.tolist()[:10]}"
        )
    records = (
        data.sort_values(["ptb_ecg_id", "signal_key", "row_id"])
        .drop_duplicates("signal_key")
        .reset_index(drop=True)
    )
    if len(records) != 700:
        raise ValueError(f"Expected 700 unique signals, found {len(records)}")
    return records


def reconstruct_ten_second_leads(
    lead_cutouts: np.ndarray,
    ecg_format: str,
    number_of_pages: int,
) -> np.ndarray:
    """Place 12x1, 3x4, or 6x2 cutouts on a [5000,12] timeline."""
    lead_cutouts = np.asarray(lead_cutouts, dtype=np.float32)
    if lead_cutouts.ndim != 2 or lead_cutouts.shape[1] != 12:
        raise ValueError(f"Expected lead cutouts [samples,12], got {lead_cutouts.shape}")
    if not np.isfinite(lead_cutouts).all():
        raise ValueError("Raw lead cutouts contain NaN or infinite values")

    page_count = int(number_of_pages)
    layout = str(ecg_format).split("+", 1)[0].strip()
    if layout == "12x1":
        if page_count != 1 or lead_cutouts.shape[0] != FULL_LENGTH_IN:
            raise ValueError(
                f"12x1 expects one [5000,12] page, got pages={page_count}, "
                f"shape={lead_cutouts.shape}"
            )
        return lead_cutouts.copy()

    if layout == "3x4":
        if page_count not in (1, 2, 4):
            raise ValueError(f"Unsupported 3x4 page count: {page_count}")
        expected_length = 1250 * page_count
        lead_groups: Sequence[Sequence[int]] = (
            range(0, 3), range(3, 6), range(6, 9), range(9, 12)
        )
    elif layout == "6x2":
        if page_count not in (1, 2):
            raise ValueError(f"Unsupported 6x2 page count: {page_count}")
        expected_length = 2500 * page_count
        lead_groups = (range(0, 6), range(6, 12))
    else:
        raise ValueError(f"Unsupported ECG layout: {ecg_format!r}")
    if lead_cutouts.shape[0] != expected_length:
        raise ValueError(
            f"{ecg_format} pages={page_count} expects {expected_length} samples, "
            f"got {lead_cutouts.shape[0]}"
        )

    time_windows = FULL_LENGTH_IN // expected_length
    output = np.full((FULL_LENGTH_IN, 12), np.nan, dtype=np.float32)
    for group_index, lead_group in enumerate(lead_groups):
        start = (group_index % time_windows) * expected_length
        stop = start + expected_length
        for lead_index in lead_group:
            output[start:stop, lead_index] = lead_cutouts[:, lead_index]
    return output


def replace_with_full_rhythm_leads(
    signal_10s: np.ndarray,
    rhythm_signal: np.ndarray,
    expected_rhythm_leads: int,
) -> np.ndarray:
    rhythm_signal = np.asarray(rhythm_signal, dtype=np.float32)
    if rhythm_signal.ndim != 2 or rhythm_signal.shape[0] != FULL_LENGTH_IN:
        raise ValueError(f"Expected rhythm signal [5000,n], got {rhythm_signal.shape}")
    count = rhythm_signal.shape[1]
    if count != int(expected_rhythm_leads) or count not in RHYTHM_LEAD_INDICES:
        raise ValueError(
            f"Invalid rhythm-lead count: metadata={expected_rhythm_leads}, array={count}"
        )
    if rhythm_signal.size and not np.isfinite(rhythm_signal).all():
        raise ValueError("Rhythm signal contains NaN or infinite values")
    output = signal_10s.copy()
    for rhythm_index, lead_index in enumerate(RHYTHM_LEAD_INDICES[count]):
        output[:, lead_index] = rhythm_signal[:, rhythm_index]
    return output


def finite_runs(mask: np.ndarray) -> Iterable[Tuple[int, int]]:
    padded = np.concatenate(([False], mask.astype(bool), [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return zip(starts.tolist(), stops.tolist())


def resample_to_model_rate(signal_500hz: np.ndarray) -> np.ndarray:
    """Downsample every observed run 500->100 Hz without crossing missing gaps."""
    signal_500hz = np.asarray(signal_500hz, dtype=np.float32)
    if signal_500hz.shape != (FULL_LENGTH_IN, 12):
        raise ValueError(f"Expected [5000,12], got {signal_500hz.shape}")
    output = np.full((MODEL_LENGTH, 12), np.nan, dtype=np.float32)
    for lead_index in range(12):
        finite = np.isfinite(signal_500hz[:, lead_index])
        for start, stop in finite_runs(finite):
            if start % 5 or stop % 5:
                raise ValueError(
                    f"Lead {LEAD_NAMES[lead_index]} run [{start},{stop}) is not 5-aligned"
                )
            target_length = (stop - start) // 5
            values = resample_poly(signal_500hz[start:stop, lead_index], 1, 5)
            if len(values) != target_length:
                values = resample(signal_500hz[start:stop, lead_index], target_length)
            output[start // 5:stop // 5, lead_index] = values.astype(np.float32)
    return output


def encode_external_labels(label_json: str) -> np.ndarray:
    values = json.loads(label_json)
    if not isinstance(values, list):
        raise TypeError("diagnostic_labels_json must decode to a list")
    unknown = sorted(set(values) - set(LABEL_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown PM diagnostic labels: {unknown}")
    output = np.zeros(len(LABELS), dtype=np.float32)
    for label in values:
        output[LABEL_TO_INDEX[label]] = 1.0
    return output


def prepare_external_dataset(data_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    data_csv = Path(data_csv)
    if not data_csv.is_file():
        raise FileNotFoundError(f"PM input CSV not found: {data_csv}")
    records = validate_and_select_signal_rows(pd.read_csv(data_csv))
    lead_paths = records["signal_file_path"].drop_duplicates().tolist()
    rhythm_paths = records["rhythm_signal_file_path"].drop_duplicates().tolist()
    if len(lead_paths) != 1 or len(rhythm_paths) != 1:
        raise ValueError(
            f"Expected one leads NPZ and one rhythms NPZ, got {lead_paths}, {rhythm_paths}"
        )

    signals: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with np.load(lead_paths[0], allow_pickle=False) as lead_archive, np.load(
        rhythm_paths[0], allow_pickle=False
    ) as rhythm_archive:
        if set(records["signal_key"]) != set(lead_archive.files):
            raise KeyError("CSV signal_key values do not exactly match leads.npz")
        if set(records["rhythm_signal_key"]) != set(rhythm_archive.files):
            raise KeyError("CSV rhythm_signal_key values do not exactly match rhythms.npz")
        for row in tqdm(
            records.itertuples(index=False),
            total=len(records),
            desc="PM signals",
            mininterval=30.0,
            miniters=1000,
        ):
            signal = reconstruct_ten_second_leads(
                lead_archive[row.signal_key], row.ecg_format, row.ecg_number_of_pages
            )
            signal = replace_with_full_rhythm_leads(
                signal,
                rhythm_archive[row.rhythm_signal_key],
                row.ecg_number_of_rhythm_leads,
            )
            signals.append(resample_to_model_rate(signal))
            labels.append(encode_external_labels(row.diagnostic_labels_json))

    signal_array = np.stack(signals).astype(np.float32, copy=False)
    label_array = np.stack(labels).astype(np.float32, copy=False)
    if signal_array.shape != (700, MODEL_LENGTH, 12):
        raise AssertionError(f"Unexpected PM signal shape: {signal_array.shape}")
    if label_array.shape != (700, len(LABELS)):
        raise AssertionError(f"Unexpected PM label shape: {label_array.shape}")
    for label in EXCLUDED_LABELS:
        if label_array[:, LABEL_TO_INDEX[label]].sum() != 0:
            raise ValueError(f"Excluded label {label} unexpectedly has positives")
    for index in EVALUATED_INDICES:
        positives = int(label_array[:, index].sum())
        if positives == 0 or positives == len(label_array):
            raise ValueError(
                f"Label {LABELS[index]} lacks both classes: positives={positives}"
            )
    return signal_array, label_array


def sample_zscore_with_nan(signals: np.ndarray) -> np.ndarray:
    means = np.nanmean(signals, axis=(1, 2), keepdims=True)
    stds = np.nanstd(signals, axis=(1, 2), keepdims=True)
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or np.any(stds <= 0):
        raise ValueError("Cannot standardize empty or constant signals")
    return ((signals - means) / stds).astype(np.float32)


def sample_zscore_complete(signals: np.ndarray) -> np.ndarray:
    if not np.isfinite(signals).all():
        raise ValueError("Complete-signal standardization received missing values")
    means = np.mean(signals, axis=(1, 2), keepdims=True)
    stds = np.std(signals, axis=(1, 2), keepdims=True)
    if np.any(stds <= 0):
        raise ValueError("Cannot standardize constant signals")
    return ((signals - means) / stds).astype(np.float32)


def prepare_standard_external_input(signals: np.ndarray) -> np.ndarray:
    """Match the original Medformer/TimeXer external-test preprocessing."""
    standardized = sample_zscore_with_nan(signals)
    return np.nan_to_num(standardized, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )


def save_auroc_outputs(
    labels: np.ndarray,
    scores: np.ndarray,
    fold: int,
    output_root: Path,
    method: str,
    dpi: int = 300,
) -> float:
    if labels.shape != (700, len(LABELS)) or scores.shape != labels.shape:
        raise ValueError(f"Invalid labels/scores: {labels.shape}, {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("Predicted scores contain NaN or infinite values")

    curves: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    rows: List[Dict[str, object]] = []
    aurocs: List[float] = []
    for index in EVALUATED_INDICES:
        y_true = labels[:, index]
        fpr, tpr, _ = roc_curve(y_true, scores[:, index])
        class_auroc = float(auc(fpr, tpr))
        curves[index] = (fpr, tpr)
        aurocs.append(class_auroc)
        positives = int(y_true.sum())
        rows.append(
            {
                "fold": fold,
                "label_index": index,
                "label": LABELS[index],
                "n_samples": len(y_true),
                "positive_samples": positives,
                "negative_samples": len(y_true) - positives,
                "auroc": class_auroc,
            }
        )
    macro_auroc = float(np.mean(aurocs))
    table = pd.DataFrame(rows)
    table["macro_auroc_20classes"] = macro_auroc
    table["excluded_from_mean"] = ",".join(EXCLUDED_LABELS)

    output_root = Path(output_root)
    table_dir = output_root / "table"
    image_dir = output_root / "image"
    table_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    table_path = table_dir / f"sub_20classes_{fold}fold.csv"
    image_path = image_dir / f"sub_20classes_{fold}fold.png"
    table.to_csv(table_path, index=False, float_format="%.6f")

    figure, axis = plt.subplots(figsize=(11.5, 8.5))
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(EVALUATED_INDICES)))
    for color, index, class_auroc in zip(colors, EVALUATED_INDICES, aurocs):
        fpr, tpr = curves[index]
        axis.plot(
            fpr,
            tpr,
            color=color,
            linewidth=1.35,
            label=f"{index:02d} {LABELS[index]} (AUROC={class_auroc:.3f})",
        )
    axis.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Chance")
    axis.set(xlim=(0.0, 1.0), ylim=(0.0, 1.02))
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title(
        f"PM-ECG-ID external evaluation - {method} - fold {fold}\n"
        f"Macro AUROC over 20 available subclasses = {macro_auroc:.4f}"
    )
    axis.grid(alpha=0.2, linewidth=0.5)
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    figure.tight_layout()
    figure.savefig(image_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print(f"fold {fold}: {method} macro AUROC (20 classes) = {macro_auroc:.6f}")
    print(f"  {table_path}")
    print(f"  {image_path}")
    return macro_auroc
