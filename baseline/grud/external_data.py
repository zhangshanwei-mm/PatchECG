#!/usr/bin/env python3
"""Read-only loaders for the Chaoyang and PM external validation sets."""

from __future__ import annotations

import json
from typing import Iterable, List, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.signal import resample, resample_poly

from config import (
    CHAOYANG_AF_12X1,
    CHAOYANG_AF_6X2,
    CHAOYANG_NAF,
    LABELS,
    LABEL_TO_INDEX,
    N_FEATURES,
    N_STEPS,
    PM_DATA_CSV,
)


SAMPLING_RATE_IN = 500
FULL_LENGTH_IN = 5000
LEAD_NAMES = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)
RHYTHM_LEAD_INDICES = {0: (), 1: (1,), 3: (1, 6, 10)}


def load_chaoyang() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the three supplied HDF5 files without altering their contents."""
    arrays = []
    sources = []
    for path, source_name, expected_n in (
        (CHAOYANG_AF_6X2, "AF_6x2", 100),
        (CHAOYANG_AF_12X1, "AF_12x1", 100),
        (CHAOYANG_NAF, "NAF", 200),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Chaoyang input is missing: {path}")
        with h5py.File(path, "r") as handle:
            if "data" not in handle:
                raise KeyError(f"{path} does not contain the 'data' dataset.")
            data = np.asarray(handle["data"][:], dtype=np.float32)
        if data.shape != (expected_n, N_STEPS, N_FEATURES):
            raise ValueError(f"Unexpected Chaoyang shape in {path}: {data.shape}")
        arrays.append(data)
        sources.extend([source_name] * expected_n)
    signals = np.concatenate(arrays, axis=0)
    labels = np.concatenate(
        (np.ones(200, dtype=np.float32), np.zeros(200, dtype=np.float32))
    )
    return signals, labels, np.asarray(sources)


def validate_and_select_pm_rows(data: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "row_id",
        "ptb_ecg_id",
        "signal_file_path",
        "signal_key",
        "rhythm_signal_file_path",
        "rhythm_signal_key",
        "ecg_format",
        "ecg_number_of_pages",
        "ecg_number_of_rhythm_leads",
        "diagnostic_labels_json",
    }
    missing = sorted(required_columns - set(data.columns))
    if missing:
        raise KeyError(f"PM data.csv is missing columns: {missing}")
    constant_columns = [
        "ptb_ecg_id",
        "signal_file_path",
        "rhythm_signal_file_path",
        "rhythm_signal_key",
        "ecg_format",
        "ecg_number_of_pages",
        "ecg_number_of_rhythm_leads",
        "diagnostic_labels_json",
    ]
    grouped = data.groupby("signal_key", sort=False)[constant_columns].nunique(
        dropna=False
    )
    conflicts = grouped.gt(1).any(axis=1)
    if conflicts.any():
        bad_keys = conflicts[conflicts].index.tolist()
        raise ValueError(f"Inconsistent PM metadata: {bad_keys[:10]}")
    records = (
        data.sort_values(["ptb_ecg_id", "signal_key", "row_id"])
        .drop_duplicates("signal_key")
        .reset_index(drop=True)
    )
    if len(records) != 700 or records["ptb_ecg_id"].nunique() != 100:
        raise ValueError(
            "PM external set must contain 700 signal samples from 100 source ECGs; "
            f"found {len(records)} and {records['ptb_ecg_id'].nunique()}."
        )
    return records


def reconstruct_ten_second_leads(
    lead_cutouts: np.ndarray,
    ecg_format: str,
    number_of_pages: int,
) -> np.ndarray:
    lead_cutouts = np.asarray(lead_cutouts, dtype=np.float32)
    if lead_cutouts.ndim != 2 or lead_cutouts.shape[1] != N_FEATURES:
        raise ValueError(f"Expected lead cutouts [samples, 12], got {lead_cutouts.shape}")
    if not np.isfinite(lead_cutouts).all():
        raise ValueError("PM lead cutouts contain non-finite values.")
    page_count = int(number_of_pages)
    layout = str(ecg_format).split("+", 1)[0]
    if layout == "12x1":
        if page_count != 1 or lead_cutouts.shape[0] != FULL_LENGTH_IN:
            raise ValueError(
                f"12x1 expects [5000, 12], got pages={page_count}, "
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
        raise ValueError(f"Unsupported PM ECG layout: {ecg_format!r}")
    if lead_cutouts.shape[0] != expected_length:
        raise ValueError(
            f"{ecg_format}, pages={page_count} expects {expected_length} samples, "
            f"got {lead_cutouts.shape[0]}"
        )
    number_of_windows = FULL_LENGTH_IN // expected_length
    signal = np.full((FULL_LENGTH_IN, N_FEATURES), np.nan, dtype=np.float32)
    for group_index, lead_group in enumerate(lead_groups):
        start = (group_index % number_of_windows) * expected_length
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
        raise ValueError(f"Expected rhythm signal [5000, n], got {rhythm_signal.shape}")
    count = rhythm_signal.shape[1]
    if count != int(expected_rhythm_leads) or count not in RHYTHM_LEAD_INDICES:
        raise ValueError(
            f"Inconsistent or unsupported rhythm lead count: data={count}, "
            f"metadata={expected_rhythm_leads}"
        )
    if rhythm_signal.size and not np.isfinite(rhythm_signal).all():
        raise ValueError("PM rhythm signal contains non-finite values.")
    result = signal.copy()
    for rhythm_index, lead_index in enumerate(RHYTHM_LEAD_INDICES[count]):
        result[:, lead_index] = rhythm_signal[:, rhythm_index]
    return result


def finite_runs(mask: np.ndarray) -> Iterable[Tuple[int, int]]:
    padded = np.concatenate(([False], mask.astype(bool), [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return zip(starts.tolist(), stops.tolist())


def resample_to_model_rate(signal_500hz: np.ndarray) -> np.ndarray:
    signal_500hz = np.asarray(signal_500hz, dtype=np.float32)
    if signal_500hz.shape != (FULL_LENGTH_IN, N_FEATURES):
        raise ValueError(f"Expected [5000, 12], got {signal_500hz.shape}")
    output = np.full((N_STEPS, N_FEATURES), np.nan, dtype=np.float32)
    for lead_index in range(N_FEATURES):
        finite = np.isfinite(signal_500hz[:, lead_index])
        for start, stop in finite_runs(finite):
            if start % 5 or stop % 5:
                raise ValueError(
                    f"Lead {LEAD_NAMES[lead_index]} finite run [{start}, {stop}) "
                    "is not aligned to the 500-to-100 Hz factor."
                )
            output_start, output_stop = start // 5, stop // 5
            target_length = output_stop - output_start
            segment = signal_500hz[start:stop, lead_index]
            downsampled = resample_poly(segment, up=1, down=5).astype(np.float32)
            if len(downsampled) != target_length:
                downsampled = resample(segment, target_length).astype(np.float32)
            output[output_start:output_stop, lead_index] = downsampled
    return output


def encode_pm_labels(label_json: str) -> np.ndarray:
    encoded = np.zeros(len(LABELS), dtype=np.float32)
    labels = json.loads(label_json)
    if not isinstance(labels, list):
        raise TypeError("diagnostic_labels_json must decode to a list.")
    unknown = sorted(set(labels) - set(LABEL_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown PM diagnostic subclass labels: {unknown}")
    for label in labels:
        encoded[LABEL_TO_INDEX[label]] = 1.0
    return encoded


def load_pm_dataset() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Reconstruct the 700 PM signals exactly as the supplied evaluation code."""
    if not PM_DATA_CSV.is_file():
        raise FileNotFoundError(f"PM data.csv is missing: {PM_DATA_CSV}")
    records = validate_and_select_pm_rows(pd.read_csv(PM_DATA_CSV))
    lead_paths = records["signal_file_path"].drop_duplicates().tolist()
    rhythm_paths = records["rhythm_signal_file_path"].drop_duplicates().tolist()
    if len(lead_paths) != 1 or len(rhythm_paths) != 1:
        raise ValueError(
            f"Expected one PM leads archive and one rhythm archive, got "
            f"{lead_paths} and {rhythm_paths}"
        )
    signals: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with np.load(lead_paths[0], allow_pickle=False) as lead_archive, np.load(
        rhythm_paths[0], allow_pickle=False
    ) as rhythm_archive:
        if set(records["signal_key"]) != set(lead_archive.files):
            raise KeyError("PM signal_key values do not match leads.npz keys.")
        if set(records["rhythm_signal_key"]) != set(rhythm_archive.files):
            raise KeyError("PM rhythm_signal_key values do not match rhythms.npz keys.")
        for row in records.itertuples(index=False):
            signal = reconstruct_ten_second_leads(
                lead_archive[row.signal_key],
                row.ecg_format,
                row.ecg_number_of_pages,
            )
            signal = replace_with_full_rhythm_leads(
                signal,
                rhythm_archive[row.rhythm_signal_key],
                row.ecg_number_of_rhythm_leads,
            )
            signals.append(resample_to_model_rate(signal))
            labels.append(encode_pm_labels(row.diagnostic_labels_json))
    signal_array = np.stack(signals).astype(np.float32, copy=False)
    label_array = np.stack(labels).astype(np.float32, copy=False)
    if signal_array.shape != (700, N_STEPS, N_FEATURES):
        raise AssertionError(f"Unexpected PM signal shape: {signal_array.shape}")
    if label_array.shape != (700, len(LABELS)):
        raise AssertionError(f"Unexpected PM label shape: {label_array.shape}")
    return records, signal_array, label_array
