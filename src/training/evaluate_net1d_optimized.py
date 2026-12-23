#!/usr/bin/env python3
"""Evaluate the validation-selected Net1D model on 700 PM-ECG-ID signals."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchecg_paths as paths

import argparse
import gc
import json
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample, resample_poly
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


DATA_CSV = paths.PM_CSV
SAMPLING_RATE_IN = 500
SAMPLING_RATE_MODEL = 100
FULL_DURATION_SECONDS = 10
FULL_LENGTH_IN = SAMPLING_RATE_IN * FULL_DURATION_SECONDS
MODEL_LENGTH = SAMPLING_RATE_MODEL * FULL_DURATION_SECONDS
PATCH_LENGTH = 64
NUMBER_OF_PATCHES = 15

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

# PM-ECG-ID 的完整 rhythm strips：1R=II；3R=II、V1、V5。
RHYTHM_LEAD_INDICES = {
    0: (),
    1: (1,),
    3: (1, 6, 10),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained PatchECG encoder variant on PM-ECG-ID "
            "(700 signal-level samples)."
        )
    )
    parser.add_argument("--data-csv", type=Path, default=DATA_CSV)
    parser.add_argument(
        "--encoder-type",
        required=True,
        choices=("projection", "net1d", "ecgfounder"),
    )
    parser.add_argument(
        "--checkpoint-pattern",
        required=True,
        help="Absolute checkpoint path containing a {fold} placeholder.",
    )
    parser.add_argument("--reference-src", type=Path, default=paths.MODELS)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument(
        "--method-name",
        default=None,
        help="Display name used in ROC figure titles.",
    )
    parser.add_argument(
        "--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
        choices=[1, 2, 3, 4, 5],
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--normalization",
        choices=("auto", "none", "global"),
        default="auto",
        help=(
            "Input normalization. 'auto' reads the setting from the first "
            "selected training checkpoint."
        ),
    )
    parser.add_argument(
        "--mask-rule",
        choices=("any", "all"),
        default="all",
        help="A patch is absent when any or all of its 64 samples are NaN.",
    )
    parser.add_argument(
        "--device", default="auto",
        help="auto, cpu, cuda, or a CUDA device such as cuda:0",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} was requested, but CUDA is unavailable.")
    return device


def load_reference_classes(reference_src: Path, encoder_type: str):
    reference_src = reference_src.resolve()
    if not reference_src.is_dir():
        raise FileNotFoundError(f"Reference source directory not found: {reference_src}")
    reference_text = str(reference_src)
    if reference_text not in sys.path:
        sys.path.insert(0, reference_text)

    # Import the exact network definitions used by each training program.
    if encoder_type == "projection":
        from code_v5_projection import (  # pylint: disable=import-error,import-outside-toplevel
            Projection1,
        )
        encoder_class = Projection1
    elif encoder_type == "net1d":
        from code_v5_eval import (  # pylint: disable=import-error,import-outside-toplevel
            Net1D,
        )
        encoder_class = Net1D
    elif encoder_type == "ecgfounder":
        sys.path.insert(0, str(paths.MODELS / "ecgfounder/PatchEncoder/src"))
        from net1d import Net1D  # pylint: disable=import-error,import-outside-toplevel
        encoder_class = Net1D
    else:
        raise ValueError(f"Unsupported encoder type: {encoder_type!r}")

    from my_transformer import (  # pylint: disable=import-error,import-outside-toplevel
        VisionTransformer_2dembedding_v2,
    )

    return encoder_class, VisionTransformer_2dembedding_v2


def validate_and_select_signal_rows(data: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "row_id", "ptb_ecg_id", "signal_file_path", "signal_key",
        "rhythm_signal_file_path", "rhythm_signal_key", "ecg_format",
        "ecg_number_of_pages", "ecg_number_of_rhythm_leads",
        "diagnostic_labels_json",
    }
    missing = sorted(required_columns - set(data.columns))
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
        bad_keys = conflicts[conflicts].index.tolist()
        raise ValueError(f"Inconsistent metadata for signal_key values: {bad_keys[:10]}")

    records = (
        data.sort_values(["ptb_ecg_id", "signal_key", "row_id"])
        .drop_duplicates("signal_key")
        .reset_index(drop=True)
    )
    if len(records) != 700:
        raise ValueError(f"Expected 700 unique signal_key samples, found {len(records)}")
    if records["ptb_ecg_id"].nunique() != 100:
        raise ValueError(
            f"Expected 100 source PTB-XL ECGs, found {records['ptb_ecg_id'].nunique()}"
        )
    return records


def reconstruct_ten_second_leads(
    lead_cutouts: np.ndarray,
    ecg_format: str,
    number_of_pages: int,
) -> np.ndarray:
    """Place lead cutouts on one [5000, 12] ten-second timeline."""
    lead_cutouts = np.asarray(lead_cutouts, dtype=np.float32)
    if lead_cutouts.ndim != 2 or lead_cutouts.shape[1] != 12:
        raise ValueError(f"Expected lead cutouts shaped [samples, 12], got {lead_cutouts.shape}")
    if not np.isfinite(lead_cutouts).all():
        raise ValueError("Raw lead cutouts contain NaN or infinite values.")

    page_count = int(number_of_pages)
    layout = str(ecg_format).split("+", 1)[0]

    if layout == "12x1":
        if page_count != 1 or lead_cutouts.shape[0] != FULL_LENGTH_IN:
            raise ValueError(
                f"12x1 expects one [5000, 12] signal, got pages={page_count}, "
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
            f"{ecg_format} with {page_count} page(s) expects {expected_length} samples "
            f"per lead, got {lead_cutouts.shape[0]}"
        )
    if FULL_LENGTH_IN % expected_length != 0:
        raise ValueError(
            f"Cutout length {expected_length} does not divide the 10-second timeline."
        )

    number_of_time_windows = FULL_LENGTH_IN // expected_length
    signal_10s = np.full((FULL_LENGTH_IN, 12), np.nan, dtype=np.float32)
    for group_index, lead_group in enumerate(lead_groups):
        start = (group_index % number_of_time_windows) * expected_length
        stop = start + expected_length
        for lead_index in lead_group:
            signal_10s[start:stop, lead_index] = lead_cutouts[:, lead_index]
    return signal_10s


def replace_with_full_rhythm_leads(
    signal_10s: np.ndarray,
    rhythm_signal: np.ndarray,
    expected_rhythm_leads: int,
) -> np.ndarray:
    rhythm_signal = np.asarray(rhythm_signal, dtype=np.float32)
    if rhythm_signal.ndim != 2 or rhythm_signal.shape[0] != FULL_LENGTH_IN:
        raise ValueError(
            f"Expected rhythm signal shaped [5000, n_rhythm], got {rhythm_signal.shape}"
        )
    number_of_rhythms = rhythm_signal.shape[1]
    if number_of_rhythms != int(expected_rhythm_leads):
        raise ValueError(
            f"Metadata says {expected_rhythm_leads} rhythm leads, but NPZ has "
            f"{number_of_rhythms}."
        )
    if number_of_rhythms not in RHYTHM_LEAD_INDICES:
        raise ValueError(f"Unsupported number of rhythm leads: {number_of_rhythms}")
    if rhythm_signal.size and not np.isfinite(rhythm_signal).all():
        raise ValueError("Rhythm signal contains NaN or infinite values.")

    result = signal_10s.copy()
    for rhythm_index, lead_index in enumerate(RHYTHM_LEAD_INDICES[number_of_rhythms]):
        result[:, lead_index] = rhythm_signal[:, rhythm_index]
    return result


def finite_runs(mask: np.ndarray) -> Iterable[Tuple[int, int]]:
    padded = np.concatenate(([False], mask.astype(bool), [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return zip(starts.tolist(), stops.tolist())


def resample_to_model_rate(signal_500hz: np.ndarray) -> np.ndarray:
    """Downsample finite runs from 500 Hz to 100 Hz while preserving NaN gaps."""
    signal_500hz = np.asarray(signal_500hz, dtype=np.float32)
    if signal_500hz.shape != (FULL_LENGTH_IN, 12):
        raise ValueError(f"Expected [5000, 12], got {signal_500hz.shape}")

    output = np.full((MODEL_LENGTH, 12), np.nan, dtype=np.float32)
    for lead_index in range(12):
        finite = np.isfinite(signal_500hz[:, lead_index])
        for start, stop in finite_runs(finite):
            if start % 5 or stop % 5:
                raise ValueError(
                    f"Lead {LEAD_NAMES[lead_index]} has a finite run not aligned to 5 samples: "
                    f"[{start}, {stop})"
                )
            output_start = start // 5
            output_stop = stop // 5
            target_length = output_stop - output_start
            segment = signal_500hz[start:stop, lead_index]
            downsampled = resample_poly(segment, up=1, down=5).astype(np.float32)
            if len(downsampled) != target_length:
                downsampled = resample(segment, target_length).astype(np.float32)
            output[output_start:output_stop, lead_index] = downsampled
    return output


def encode_labels(label_json: str) -> np.ndarray:
    encoded = np.zeros(len(LABELS), dtype=np.float32)
    labels = json.loads(label_json)
    if not isinstance(labels, list):
        raise TypeError(f"diagnostic_labels_json must decode to a list, got {type(labels)!r}")
    unknown = sorted(set(labels) - set(LABEL_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown diagnostic subclass labels: {unknown}")
    for label in labels:
        encoded[LABEL_TO_INDEX[label]] = 1.0
    return encoded


def prepare_external_dataset(
    data_csv: Path,
    normalization: str,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if not data_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {data_csv}")
    records = validate_and_select_signal_rows(pd.read_csv(data_csv))

    lead_paths = records["signal_file_path"].drop_duplicates().tolist()
    rhythm_paths = records["rhythm_signal_file_path"].drop_duplicates().tolist()
    if len(lead_paths) != 1 or len(rhythm_paths) != 1:
        raise ValueError(
            f"Expected one leads NPZ and one rhythms NPZ, got {lead_paths} and {rhythm_paths}"
        )

    patches: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with np.load(lead_paths[0], allow_pickle=False) as lead_archive, np.load(
        rhythm_paths[0], allow_pickle=False
    ) as rhythm_archive:
        if set(records["signal_key"]) != set(lead_archive.files):
            raise KeyError("data.csv signal_key values do not exactly match leads.npz keys.")
        if set(records["rhythm_signal_key"]) != set(rhythm_archive.files):
            raise KeyError("data.csv rhythm_signal_key values do not exactly match rhythms.npz keys.")

        for row in tqdm(
            records.itertuples(index=False), total=len(records), desc="Preprocessing signals"
        ):
            lead_cutouts = lead_archive[row.signal_key]
            rhythm_signal = rhythm_archive[row.rhythm_signal_key]
            signal_10s = reconstruct_ten_second_leads(
                lead_cutouts, row.ecg_format, row.ecg_number_of_pages
            )
            signal_10s = replace_with_full_rhythm_leads(
                signal_10s, rhythm_signal, row.ecg_number_of_rhythm_leads
            )
            signal_100hz = resample_to_model_rate(signal_10s).T  # [12, 1000]
            if signal_100hz.shape != (12, MODEL_LENGTH):
                raise AssertionError(f"Unexpected model input shape: {signal_100hz.shape}")

            if normalization == "global":
                mean = float(np.nanmean(signal_100hz))
                std = float(np.nanstd(signal_100hz))
                if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
                    raise ValueError(
                        f"Invalid normalization for {row.signal_key}: "
                        f"mean={mean}, std={std}"
                    )
                signal_100hz = (signal_100hz - mean) / std
            elif normalization != "none":
                raise ValueError(f"Unknown normalization: {normalization}")

            # 与参考 MyDataset 一致：不重叠64点窗口，只使用前15个patch（前960点）。
            sample_patches = np.ascontiguousarray(
                signal_100hz[:, : NUMBER_OF_PATCHES * PATCH_LENGTH].reshape(
                    12, NUMBER_OF_PATCHES, PATCH_LENGTH
                )
            )
            patches.append(sample_patches)
            labels.append(encode_labels(row.diagnostic_labels_json))

    patch_array = np.stack(patches).astype(np.float32, copy=False)
    label_array = np.stack(labels).astype(np.float32, copy=False)
    if patch_array.shape != (700, 12, NUMBER_OF_PATCHES, PATCH_LENGTH):
        raise AssertionError(f"Unexpected patch array shape: {patch_array.shape}")
    if label_array.shape != (700, 23):
        raise AssertionError(f"Unexpected label array shape: {label_array.shape}")
    for label in EXCLUDED_LABELS:
        index = LABEL_TO_INDEX[label]
        if label_array[:, index].sum() != 0:
            raise ValueError(f"Excluded label {label} unexpectedly has positive samples.")
    for index in EVALUATED_INDICES:
        positives = int(label_array[:, index].sum())
        if positives == 0 or positives == len(label_array):
            raise ValueError(
                f"Evaluated label {LABELS[index]} does not contain both classes: "
                f"positives={positives}, total={len(label_array)}"
            )
    return records, patch_array, label_array


def build_models(
    checkpoint_path: Path,
    device: torch.device,
    reference_src: Path,
    encoder_type: str,
):
    Encoder, VisionTransformer = load_reference_classes(reference_src, encoder_type)
    if encoder_type == "projection":
        # code_v5_projection.py uses bias=0.1; nn.Linear treats it as True.
        patch_encoder = Encoder(
            input_dim=PATCH_LENGTH,
            output_dim=768,
            bias=0.1,
        )
    elif encoder_type == "net1d":
        patch_encoder = Encoder(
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
    elif encoder_type == "ecgfounder":
        patch_encoder = Encoder(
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
    else:
        raise ValueError(f"Unsupported encoder type: {encoder_type!r}")
    classifier = VisionTransformer(
        embed_dim=768,
        depth=3,
        num_heads=8,
        representation_size=None,
        num_classes=23,
        num_patch=NUMBER_OF_PATCHES,
        channel=12,
        drop_ratio=0.0,
        attn_drop_ratio=0.0,
        drop_path_ratio=0.0,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    required_keys = {"model1", "model2"}
    if not required_keys.issubset(checkpoint):
        raise KeyError(
            f"Checkpoint {checkpoint_path} is missing keys: "
            f"{sorted(required_keys - set(checkpoint))}"
        )
    patch_encoder.load_state_dict(checkpoint["model1"], strict=True)
    classifier.load_state_dict(checkpoint["model2"], strict=True)
    patch_encoder.to(device).eval()
    classifier.to(device).eval()
    return patch_encoder, classifier, checkpoint.get("training_config", {})


def resolve_normalization_from_checkpoint(
    checkpoint_path: Path,
    requested: str,
) -> str:
    if requested != "auto":
        return requested
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    training_config = checkpoint.get("training_config")
    if not isinstance(training_config, dict):
        raise KeyError(
            f"Checkpoint {checkpoint_path} has no training_config for "
            "--normalization auto. Pass --normalization explicitly."
        )
    normalization = training_config.get("normalization")
    if normalization not in {"none", "global"}:
        raise ValueError(
            f"Checkpoint {checkpoint_path} has invalid normalization: "
            f"{normalization!r}"
        )
    del checkpoint
    gc.collect()
    return normalization


def predict_probabilities(
    patches: np.ndarray,
    patch_encoder: torch.nn.Module,
    classifier: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    fold: int,
    encoder_type: str,
    mask_rule: str,
) -> np.ndarray:
    dataset = TensorDataset(torch.from_numpy(patches))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    predictions: List[np.ndarray] = []
    with torch.inference_mode():
        for (input_x,) in tqdm(loader, desc=f"Evaluating fold {fold}", leave=False):
            input_x = input_x.to(device, non_blocking=True)
            missing_values = torch.isnan(input_x)
            if mask_rule == "any":
                missing_patches = missing_values.any(dim=-1)
            elif mask_rule == "all":
                missing_patches = missing_values.all(dim=-1)
            else:
                raise ValueError(f"Unknown mask rule: {mask_rule}")
            mask_channel = (~missing_values).to(dtype=input_x.dtype)
            signal_channel = torch.nan_to_num(input_x, nan=0.0)

            batch, channels, number_of_patches, patch_length = signal_channel.shape
            if encoder_type == "projection":
                encoded = patch_encoder(signal_channel)
            elif encoder_type == "net1d":
                flat_signal = signal_channel.reshape(-1, patch_length)
                flat_mask = mask_channel.reshape(-1, patch_length)
                encoder_input = torch.stack((flat_signal, flat_mask), dim=1)
                encoded = patch_encoder(encoder_input).reshape(
                    batch, channels, number_of_patches, 768
                )
            elif encoder_type == "ecgfounder":
                flat_signal = signal_channel.reshape(-1, patch_length)
                encoded = patch_encoder(flat_signal.unsqueeze(1)).reshape(
                    batch, channels, number_of_patches, 768
                )
            else:
                raise ValueError(f"Unsupported encoder type: {encoder_type!r}")
            encoded = encoded.masked_fill(missing_patches.unsqueeze(-1), 0.0)
            probabilities = torch.sigmoid(classifier(encoded))
            predictions.append(probabilities.cpu().numpy())

    scores = np.concatenate(predictions, axis=0)
    if scores.shape != (700, 23):
        raise AssertionError(f"Unexpected prediction shape: {scores.shape}")
    return scores


def save_auroc_outputs(
    labels: np.ndarray,
    scores: np.ndarray,
    fold: int,
    table_dir: Path,
    image_dir: Path,
    dpi: int,
    method_name: str,
) -> float:
    curves: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    rows: List[Dict[str, object]] = []
    aurocs: List[float] = []
    for index in EVALUATED_INDICES:
        y_true = labels[:, index]
        y_score = scores[:, index]
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_score)
        class_auroc = float(auc(false_positive_rate, true_positive_rate))
        curves[index] = (false_positive_rate, true_positive_rate)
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
    result = pd.DataFrame(rows)
    result["macro_auroc_20classes"] = macro_auroc
    result["excluded_from_mean"] = ",".join(EXCLUDED_LABELS)

    table_path = table_dir / f"sub_20classes_{fold}fold.csv"
    result.to_csv(table_path, index=False, float_format="%.6f")

    figure, axis = plt.subplots(figsize=(11.5, 8.5))
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(EVALUATED_INDICES)))
    for color, index, class_auroc in zip(colors, EVALUATED_INDICES, aurocs):
        false_positive_rate, true_positive_rate = curves[index]
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            linewidth=1.35,
            label=f"{index:02d} {LABELS[index]} (AUROC={class_auroc:.3f})",
        )
    axis.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Chance")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title(
        f"{method_name} - PM-ECG-ID external evaluation - fold {fold}\n"
        f"Macro AUROC over 20 available subclasses = {macro_auroc:.4f}"
    )
    axis.grid(alpha=0.2, linewidth=0.5)
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
    figure.tight_layout()
    image_path = image_dir / f"sub_20classes_{fold}fold.png"
    figure.savefig(image_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)

    print(f"fold {fold}: macro AUROC (20 classes) = {macro_auroc:.6f}")
    print(f"  table: {table_path}")
    print(f"  image: {image_path}")
    return macro_auroc


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")
    if "{fold}" not in args.checkpoint_pattern:
        raise ValueError("--checkpoint-pattern must contain the literal placeholder {fold}.")

    checkpoint_paths = {
        fold: Path(args.checkpoint_pattern.format(fold=fold))
        for fold in args.folds
    }
    missing_checkpoints = [
        str(path) for path in checkpoint_paths.values() if not path.is_file()
    ]
    if missing_checkpoints:
        raise FileNotFoundError(
            f"Selected checkpoints are missing: {missing_checkpoints}"
        )
    normalization = resolve_normalization_from_checkpoint(
        checkpoint_paths[args.folds[0]], args.normalization
    )

    device = resolve_device(args.device)
    method_name = args.method_name or {
        "projection": "Ours-Projection",
        "net1d": "Ours-Net1D",
        "ecgfounder": "Ours-ECGFounder",
    }[args.encoder_type]
    args.image_dir.mkdir(parents=True, exist_ok=True)
    args.table_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Method: {method_name}")
    print(f"Encoder type: {args.encoder_type}")
    print(f"Normalization: {normalization}")
    print(f"Missing-patch rule: {args.mask_rule}")
    print(f"Excluded from macro AUROC: {list(EXCLUDED_LABELS)}")

    records, patches, labels = prepare_external_dataset(
        args.data_csv, normalization
    )
    print(f"Signal-level samples: {len(records)}")
    print(f"Source PTB-XL ECGs: {records['ptb_ecg_id'].nunique()}")
    print(f"Model patch input: {patches.shape}")
    print(f"Labels: {labels.shape}")

    fold_results: Dict[int, float] = {}
    for fold in args.folds:
        checkpoint_path = checkpoint_paths[fold]
        print(f"\nLoading fold {fold}: {checkpoint_path}")
        patch_encoder, classifier, training_config = build_models(
            checkpoint_path, device, args.reference_src, args.encoder_type
        )
        checkpoint_normalization = training_config.get("normalization")
        if (
            checkpoint_normalization in {"none", "global"}
            and checkpoint_normalization != normalization
        ):
            raise ValueError(
                f"Fold {fold} was trained with normalization "
                f"{checkpoint_normalization!r}, but evaluation uses "
                f"{normalization!r}."
            )
        scores = predict_probabilities(
            patches,
            patch_encoder,
            classifier,
            device,
            args.batch_size,
            args.num_workers,
            fold,
            args.encoder_type,
            args.mask_rule,
        )
        fold_results[fold] = save_auroc_outputs(
            labels,
            scores,
            fold,
            args.table_dir,
            args.image_dir,
            args.dpi,
            method_name,
        )
        del scores, patch_encoder, classifier, training_config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nCompleted folds:")
    for fold, macro_auroc in fold_results.items():
        print(f"  fold {fold}: {macro_auroc:.6f}")


if __name__ == "__main__":
    main()
