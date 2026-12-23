"""PM-ECG-ID reconstruction and label mapping.

The reconstruction follows:
ours/src/our-modules-patchencoder-PM-v2/code/evaluate_pmcardio.py
The reference file is read-only and is not modified.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import resample, resample_poly
from tqdm import tqdm

from constants import (
    CACHE_DIR,
    LABELS,
    LABEL_TO_INDEX,
    PM_DATA_CSV,
    PM_EXCLUDED_LABELS,
    PM_EVALUATED_INDICES,
)
from metrics import atomic_write_json

SAMPLING_RATE_IN = 500
SAMPLING_RATE_MODEL = 100
FULL_LENGTH_IN = 5000
MODEL_LENGTH = 1000
LEAD_NAMES = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)
RHYTHM_LEAD_INDICES = {0: (), 1: (1,), 3: (1, 6, 10)}


def validate_and_select_signal_rows(data: pd.DataFrame) -> pd.DataFrame:
    required = {
        "row_id", "ptb_ecg_id", "signal_file_path", "signal_key",
        "rhythm_signal_file_path", "rhythm_signal_key", "ecg_format",
        "ecg_number_of_pages", "ecg_number_of_rhythm_leads",
        "diagnostic_labels_json",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise KeyError(f"Missing PM data.csv columns: {missing}")
    constant_columns = [
        "ptb_ecg_id", "signal_file_path", "rhythm_signal_file_path",
        "rhythm_signal_key", "ecg_format", "ecg_number_of_pages",
        "ecg_number_of_rhythm_leads", "diagnostic_labels_json",
    ]
    grouped = data.groupby("signal_key", sort=False)[constant_columns].nunique(
        dropna=False
    )
    conflicts = grouped.gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError(
            f"Inconsistent metadata for signal keys: "
            f"{conflicts[conflicts].index.tolist()[:10]}"
        )
    records = (
        data.sort_values(["ptb_ecg_id", "signal_key", "row_id"])
        .drop_duplicates("signal_key")
        .reset_index(drop=True)
    )
    if len(records) != 700:
        raise ValueError(f"Expected 700 PM signals, found {len(records)}")
    if records["ptb_ecg_id"].nunique() != 100:
        raise ValueError("Expected 100 source PTB-XL ECGs in PM.")
    return records


def reconstruct_ten_second_leads(
    lead_cutouts: np.ndarray,
    ecg_format: str,
    number_of_pages: int,
) -> np.ndarray:
    lead_cutouts = np.asarray(lead_cutouts, dtype=np.float32)
    if lead_cutouts.ndim != 2 or lead_cutouts.shape[1] != 12:
        raise ValueError(f"Expected [samples,12] cutouts, got {lead_cutouts.shape}")
    if not np.isfinite(lead_cutouts).all():
        raise ValueError("Raw PM lead cutouts contain non-finite values.")
    page_count = int(number_of_pages)
    layout = str(ecg_format).split("+", 1)[0]
    if layout == "12x1":
        if page_count != 1 or lead_cutouts.shape[0] != FULL_LENGTH_IN:
            raise ValueError(
                f"12x1 expects [5000,12], got pages={page_count}, "
                f"shape={lead_cutouts.shape}"
            )
        return lead_cutouts.copy()
    if layout == "3x4":
        if page_count not in (1, 2, 4):
            raise ValueError(f"Unsupported 3x4 page count: {page_count}")
        expected_length = 1250 * page_count
        lead_groups = (range(0, 3), range(3, 6), range(6, 9), range(9, 12))
    elif layout == "6x2":
        if page_count not in (1, 2):
            raise ValueError(f"Unsupported 6x2 page count: {page_count}")
        expected_length = 2500 * page_count
        lead_groups = (range(0, 6), range(6, 12))
    else:
        raise ValueError(f"Unsupported ECG layout: {ecg_format!r}")
    if lead_cutouts.shape[0] != expected_length:
        raise ValueError(
            f"{ecg_format}/{page_count} expected {expected_length} samples, "
            f"got {lead_cutouts.shape[0]}"
        )
    windows = FULL_LENGTH_IN // expected_length
    signal = np.full((FULL_LENGTH_IN, 12), np.nan, dtype=np.float32)
    for group_index, lead_group in enumerate(lead_groups):
        start = (group_index % windows) * expected_length
        stop = start + expected_length
        for lead_index in lead_group:
            signal[start:stop, lead_index] = lead_cutouts[:, lead_index]
    return signal


def replace_with_full_rhythm_leads(
    signal: np.ndarray,
    rhythm_signal: np.ndarray,
    expected_rhythm_leads: int,
) -> np.ndarray:
    rhythm_signal = np.asarray(rhythm_signal, dtype=np.float32)
    if rhythm_signal.ndim != 2 or rhythm_signal.shape[0] != FULL_LENGTH_IN:
        raise ValueError(f"Expected rhythm [5000,n], got {rhythm_signal.shape}")
    count = rhythm_signal.shape[1]
    if count != int(expected_rhythm_leads):
        raise ValueError(
            f"Metadata rhythm count {expected_rhythm_leads}, NPZ count {count}"
        )
    if count not in RHYTHM_LEAD_INDICES:
        raise ValueError(f"Unsupported rhythm lead count: {count}")
    if rhythm_signal.size and not np.isfinite(rhythm_signal).all():
        raise ValueError("Rhythm signal contains non-finite values.")
    result = signal.copy()
    for rhythm_index, lead_index in enumerate(RHYTHM_LEAD_INDICES[count]):
        result[:, lead_index] = rhythm_signal[:, rhythm_index]
    return result


def finite_runs(mask: np.ndarray) -> Iterable[tuple[int, int]]:
    padded = np.concatenate(([False], mask.astype(bool), [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return zip(starts.tolist(), stops.tolist())


def resample_to_model_rate(signal_500hz: np.ndarray) -> np.ndarray:
    signal_500hz = np.asarray(signal_500hz, dtype=np.float32)
    if signal_500hz.shape != (FULL_LENGTH_IN, 12):
        raise ValueError(f"Expected [5000,12], got {signal_500hz.shape}")
    output = np.full((MODEL_LENGTH, 12), np.nan, dtype=np.float32)
    for lead_index in range(12):
        finite = np.isfinite(signal_500hz[:, lead_index])
        for start, stop in finite_runs(finite):
            if start % 5 or stop % 5:
                raise ValueError(
                    f"{LEAD_NAMES[lead_index]} finite run not aligned: "
                    f"[{start},{stop})"
                )
            output_start, output_stop = start // 5, stop // 5
            target_length = output_stop - output_start
            segment = signal_500hz[start:stop, lead_index]
            downsampled = resample_poly(segment, up=1, down=5).astype(np.float32)
            if len(downsampled) != target_length:
                downsampled = resample(segment, target_length).astype(np.float32)
            output[output_start:output_stop, lead_index] = downsampled
    return output


def encode_labels(label_json: str) -> np.ndarray:
    encoded = np.zeros(len(LABELS), dtype=np.uint8)
    labels = json.loads(label_json)
    if not isinstance(labels, list):
        raise TypeError("diagnostic_labels_json must contain a list.")
    unknown = sorted(set(labels) - set(LABEL_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown PM labels: {unknown}")
    for label in labels:
        encoded[LABEL_TO_INDEX[label]] = 1
    return encoded


def cache_is_valid(cache_dir: Path) -> bool:
    signal_path = cache_dir / "signals.npy"
    label_path = cache_dir / "labels.npy"
    record_path = cache_dir / "records.csv"
    if not signal_path.is_file() or not label_path.is_file() or not record_path.is_file():
        return False
    try:
        signals = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        labels = np.load(label_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError):
        return False
    return signals.shape == (700, 1000, 12) and labels.shape == (700, 23)


def prepare_pm_cache(
    data_csv: Path = PM_DATA_CSV,
    cache_dir: Path = CACHE_DIR / "pm",
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not force and cache_is_valid(cache_dir):
        return (
            np.load(cache_dir / "signals.npy", mmap_mode="r", allow_pickle=False),
            np.load(cache_dir / "labels.npy", mmap_mode="r", allow_pickle=False),
            pd.read_csv(cache_dir / "records.csv"),
        )
    if not data_csv.is_file():
        raise FileNotFoundError(f"PM input CSV not found: {data_csv}")
    records = validate_and_select_signal_rows(pd.read_csv(data_csv))
    lead_paths = records["signal_file_path"].drop_duplicates().tolist()
    rhythm_paths = records["rhythm_signal_file_path"].drop_duplicates().tolist()
    if len(lead_paths) != 1 or len(rhythm_paths) != 1:
        raise ValueError("Expected one lead NPZ and one rhythm NPZ.")

    signals, labels = [], []
    with np.load(lead_paths[0], allow_pickle=False) as leads, np.load(
        rhythm_paths[0], allow_pickle=False
    ) as rhythms:
        if set(records["signal_key"]) != set(leads.files):
            raise KeyError("PM signal keys do not exactly match leads.npz.")
        if set(records["rhythm_signal_key"]) != set(rhythms.files):
            raise KeyError("PM rhythm keys do not exactly match rhythms.npz.")
        for row in tqdm(records.itertuples(index=False), total=700, desc="PM cache"):
            signal = reconstruct_ten_second_leads(
                leads[row.signal_key], row.ecg_format, row.ecg_number_of_pages
            )
            signal = replace_with_full_rhythm_leads(
                signal, rhythms[row.rhythm_signal_key],
                row.ecg_number_of_rhythm_leads,
            )
            signals.append(resample_to_model_rate(signal))
            labels.append(encode_labels(row.diagnostic_labels_json))
    signal_array = np.stack(signals).astype(np.float32, copy=False)
    label_array = np.stack(labels).astype(np.uint8, copy=False)
    if signal_array.shape != (700, 1000, 12):
        raise AssertionError(f"Unexpected PM signal shape: {signal_array.shape}")
    for label in PM_EXCLUDED_LABELS:
        if label_array[:, LABEL_TO_INDEX[label]].sum() != 0:
            raise ValueError(f"Excluded PM label unexpectedly positive: {label}")
    for index in PM_EVALUATED_INDICES:
        positives = int(label_array[:, index].sum())
        if positives == 0 or positives == 700:
            raise ValueError(f"PM label lacks both classes: {LABELS[index]}")

    signal_tmp = cache_dir / "signals.tmp.npy"
    label_tmp = cache_dir / "labels.tmp.npy"
    np.save(signal_tmp, signal_array, allow_pickle=False)
    np.save(label_tmp, label_array, allow_pickle=False)
    os.replace(signal_tmp, cache_dir / "signals.npy")
    os.replace(label_tmp, cache_dir / "labels.npy")
    records.to_csv(cache_dir / "records.csv", index=False)
    atomic_write_json(
        cache_dir / "metadata.json",
        {
            "source_csv": str(data_csv),
            "n_signal_samples": 700,
            "n_source_ecgs": int(records["ptb_ecg_id"].nunique()),
            "signal_shape": [700, 1000, 12],
            "labels": list(LABELS),
            "evaluated_labels": [LABELS[index] for index in PM_EVALUATED_INDICES],
            "excluded_from_macro_auroc": list(PM_EXCLUDED_LABELS),
            "reconstruction_reference": (
                "ours/src/our-modules-patchencoder-PM-v2/"
                "code/evaluate_pmcardio.py"
            ),
        },
    )
    return (
        np.load(cache_dir / "signals.npy", mmap_mode="r", allow_pickle=False),
        np.load(cache_dir / "labels.npy", mmap_mode="r", allow_pickle=False),
        records,
    )
