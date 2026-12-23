#!/usr/bin/env python3
"""Evaluate completed BRITS checkpoints on all requested datasets."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from constants import _paths
from constants import (
    CACHE_DIR,
    CHAOYANG_AF_12X1,
    CHAOYANG_AF_6X2,
    CHAOYANG_NAF,
    FOLD_SPLITS,
    LABELS,
    LAYOUT_NAMES,
    MODEL_DIR,
    PM_DATA_CSV,
    PM_EVALUATED_INDICES,
    PM_EXCLUDED_LABELS,
    PTB_FROM_IMAGE_TO_SIGNAL,
    RESULT_DIR,
)
from data import (
    ECGDataset,
    load_ptbxl_cache,
    make_layout_ids,
    split_indices,
)
from metrics import (
    atomic_write_json,
    binary_metrics,
    multilabel_metrics,
    summarize_metrics,
)
from image_signal_data import prepare_image_signal_cache
from model import build_model
from pm_data import prepare_pm_cache
from train import build_loader, predict, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=(
            "all", "7layout", "af", "chaoyang", "pm",
            "ptb_from_image_to_signal",
        ),
        default="all",
    )
    parser.add_argument(
        "--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
        choices=range(1, 6),
    )
    parser.add_argument("--cache-dir", type=Path, default=_paths.CACHE)
    parser.add_argument("--model-root", type=Path, default=MODEL_DIR)
    parser.add_argument("--result-root", type=Path, default=RESULT_DIR)
    parser.add_argument("--pm-data-csv", type=Path, default=PM_DATA_CSV)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--force-pm-cache", action="store_true")
    parser.add_argument(
        "--image-signal-h5",
        type=Path,
        default=PTB_FROM_IMAGE_TO_SIGNAL,
    )
    parser.add_argument("--force-image-signal-cache", action="store_true")
    return parser.parse_args()


def load_fold_model(
    task: str,
    fold: int,
    model_root: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    task_dir = "multilabel" if task == "multilabel" else "AF"
    checkpoint_path = model_root / task_dir / f"fold{fold}" / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not checkpoint.get("complete", False):
        raise RuntimeError(f"Checkpoint is not marked complete: {checkpoint_path}")
    model = build_model(
        checkpoint["model_config"],
        pos_weight=checkpoint["pos_weight"],
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    checkpoint["checkpoint_path"] = str(checkpoint_path)
    return model, checkpoint


def dataframe_summary(
    frame: pd.DataFrame,
    group_columns: list[str],
    metric_columns: list[str],
) -> pd.DataFrame:
    grouped = frame.groupby(group_columns, dropna=False)[metric_columns]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
    count = grouped.count().add_suffix("_n")
    return pd.concat([mean, std, count], axis=1).reset_index()


def evaluate_7layouts(args: argparse.Namespace, device: torch.device) -> None:
    arrays = load_ptbxl_cache(args.cache_dir)
    labels = arrays["diagnostic_labels"]
    folds = np.asarray(arrays["strat_folds"])
    eligible = np.asarray(labels).sum(axis=1) > 0
    output_dir = args.result_root / "7layout"
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_rows = []
    per_class_rows = []

    for fold in args.folds:
        model, checkpoint = load_fold_model(
            "multilabel", fold, args.model_root, device
        )
        split = split_indices(folds, fold, eligible)
        test_indices = split["test"]
        thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float32)
        effective_seed = int(checkpoint["configuration"]["effective_seed"])
        for layout in range(7):
            layout_ids = make_layout_ids(
                len(test_indices),
                layout,
                effective_seed + 9_000 + layout,
            )
            dataset = ECGDataset(
                arrays["signals"],
                labels,
                test_indices,
                mode="fixed",
                layout_ids=layout_ids,
                seed=effective_seed + 10_000 + layout,
            )
            loader = build_loader(
                dataset,
                args.batch_size,
                False,
                effective_seed + 11_000 + layout,
                args.num_workers,
                device,
            )
            y_true, y_score, source_indices = predict(model, loader, device)
            metrics = multilabel_metrics(
                y_true, y_score, thresholds, LABELS
            )
            payload = {
                "task": "PTB-XL 23-label diagnostic subclasses",
                "fold": fold,
                "test_strat_fold": split["test_fold"],
                "layout": layout,
                "layout_name": LAYOUT_NAMES[layout],
                "layout_counts": {
                    str(value): int((layout_ids == value).sum())
                    for value in range(6)
                },
                "checkpoint": checkpoint["checkpoint_path"],
                "thresholds_source": "fold validation split",
                "metrics": metrics,
            }
            atomic_write_json(
                output_dir / f"fold{fold}_layout{layout}.json", payload
            )
            pd.DataFrame(metrics["per_class"]).to_csv(
                output_dir / f"fold{fold}_layout{layout}_per_class.csv",
                index=False,
                float_format="%.8f",
            )
            np.savez_compressed(
                output_dir / f"fold{fold}_layout{layout}_predictions.npz",
                y_true=y_true.astype(np.uint8),
                y_score=y_score.astype(np.float32),
                source_indices=source_indices.astype(np.int64),
                layout_ids=layout_ids.astype(np.int8),
                thresholds=thresholds,
            )
            aggregate_rows.append({
                "fold": fold,
                "test_strat_fold": split["test_fold"],
                "layout": layout,
                "layout_name": LAYOUT_NAMES[layout],
                "n_samples": metrics["n_samples"],
                "macro_auroc": metrics["macro_auroc"],
                "macro_f1": metrics["macro_f1"],
                "micro_f1": metrics["micro_f1"],
            })
            for row in metrics["per_class"]:
                per_class_rows.append({
                    "fold": fold,
                    "layout": layout,
                    "layout_name": LAYOUT_NAMES[layout],
                    **row,
                })
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(
        output_dir / "fold_layout_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    summary = dataframe_summary(
        aggregate,
        ["layout", "layout_name"],
        ["macro_auroc", "macro_f1", "micro_f1"],
    )
    summary.to_csv(
        output_dir / "summary_by_layout.csv",
        index=False,
        float_format="%.8f",
    )
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(
        output_dir / "all_per_class_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    per_class_summary = dataframe_summary(
        per_class[per_class["auroc"].notna()],
        ["layout", "layout_name", "label_index", "label"],
        ["auroc", "f1"],
    )
    per_class_summary.to_csv(
        output_dir / "per_class_summary_by_layout.csv",
        index=False,
        float_format="%.8f",
    )
    atomic_write_json(
        output_dir / "summary.json",
        {
            "folds": args.folds,
            "layout_names": LAYOUT_NAMES,
            "aggregate": aggregate_rows,
            "summary_by_layout": summary.to_dict(orient="records"),
            "per_class_summary": per_class_summary.to_dict(orient="records"),
        },
    )


def evaluate_af_ptbxl(args: argparse.Namespace, device: torch.device) -> None:
    arrays = load_ptbxl_cache(args.cache_dir)
    labels = arrays["af_labels"]
    folds = np.asarray(arrays["strat_folds"])
    output_dir = args.result_root / "AF"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in args.folds:
        model, checkpoint = load_fold_model("af", fold, args.model_root, device)
        split = split_indices(folds, fold)
        test_indices = split["test"]
        effective_seed = int(checkpoint["configuration"]["effective_seed"])
        layout_ids = make_layout_ids(
            len(test_indices), 6, effective_seed + 202
        )
        dataset = ECGDataset(
            arrays["signals"], labels, test_indices, mode="fixed",
            layout_ids=layout_ids, seed=effective_seed + 505,
        )
        loader = build_loader(
            dataset, args.batch_size, False, effective_seed + 808,
            args.num_workers, device,
        )
        y_true, y_score, source_indices = predict(model, loader, device)
        threshold = float(np.asarray(checkpoint["thresholds"])[0])
        metrics = binary_metrics(y_true, y_score, threshold)
        rows.append({"fold": fold, **metrics})
        atomic_write_json(
            output_dir / f"fold{fold}.json",
            {
                "task": "PTB-XL AF binary classification",
                "fold": fold,
                "test_strat_fold": split["test_fold"],
                "checkpoint": checkpoint["checkpoint_path"],
                "layout": 6,
                "layout_name": LAYOUT_NAMES[6],
                "metrics": metrics,
            },
        )
        np.savez_compressed(
            output_dir / f"fold{fold}_predictions.npz",
            y_true=y_true.astype(np.uint8),
            y_score=y_score.astype(np.float32),
            source_indices=source_indices.astype(np.int64),
            layout_ids=layout_ids.astype(np.int8),
            threshold=np.float32(threshold),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "fold_metrics.csv", index=False, float_format="%.8f")
    keys = [
        "auroc", "auprc", "accuracy", "f1", "sensitivity", "specificity"
    ]
    summary = summarize_metrics(rows, keys)
    atomic_write_json(
        output_dir / "summary.json",
        {"folds": args.folds, "fold_results": rows, "mean_std": summary},
    )
    summary_rows = [
        {"metric": key, **values} for key, values in summary.items()
    ]
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "summary.csv", index=False, float_format="%.8f"
    )


def load_chaoyang() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays, labels, groups = [], [], []
    definitions = [
        (CHAOYANG_AF_6X2, 1, "AF_6x2"),
        (CHAOYANG_AF_12X1, 1, "AF_12x1"),
        (CHAOYANG_NAF, 0, "NAF"),
    ]
    for path, label, group in definitions:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Chaoyang file: {path}")
        with h5py.File(path, "r") as handle:
            data = np.asarray(handle["data"][:], dtype=np.float32)
        if data.ndim != 3:
            raise ValueError(f"Unexpected Chaoyang shape in {path}: {data.shape}")
        if data.shape[1:] == (12, 1000):
            data = np.moveaxis(data, 1, 2)
        if data.shape[1:] != (1000, 12):
            raise ValueError(f"Unexpected Chaoyang shape in {path}: {data.shape}")
        arrays.append(data)
        labels.append(np.full(len(data), label, dtype=np.uint8))
        groups.append(np.full(len(data), group, dtype="<U16"))
    return np.concatenate(arrays), np.concatenate(labels), np.concatenate(groups)


def evaluate_chaoyang(args: argparse.Namespace, device: torch.device) -> None:
    signals, labels, groups = load_chaoyang()
    output_dir = args.result_root / "chaoyang"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in args.folds:
        model, checkpoint = load_fold_model("af", fold, args.model_root, device)
        dataset = ECGDataset(signals, labels, mode="fixed")
        loader = build_loader(
            dataset, args.batch_size, False,
            int(checkpoint["configuration"]["effective_seed"]) + 12_000,
            args.num_workers, device,
        )
        y_true, y_score, source_indices = predict(model, loader, device)
        threshold = float(np.asarray(checkpoint["thresholds"])[0])
        metrics = binary_metrics(y_true, y_score, threshold)
        prediction = y_score.reshape(-1) >= threshold
        subgroup = {}
        for group in ("AF_6x2", "AF_12x1", "NAF"):
            selected = groups == group
            group_true = y_true.reshape(-1)[selected]
            group_score = y_score.reshape(-1)[selected]
            group_prediction = prediction[selected]
            entry = {
                "n_samples": int(selected.sum()),
                "mean_score": float(group_score.mean()),
                "positive_prediction_rate": float(group_prediction.mean()),
            }
            if group.startswith("AF"):
                entry["sensitivity"] = float(group_prediction.mean())
            else:
                entry["specificity"] = float((~group_prediction).mean())
            subgroup[group] = entry
        rows.append({"fold": fold, **metrics})
        atomic_write_json(
            output_dir / f"fold{fold}.json",
            {
                "task": "Chaoyang AF external validation",
                "fold": fold,
                "checkpoint": checkpoint["checkpoint_path"],
                "metrics": metrics,
                "subgroups": subgroup,
            },
        )
        np.savez_compressed(
            output_dir / f"fold{fold}_predictions.npz",
            y_true=y_true.astype(np.uint8),
            y_score=y_score.astype(np.float32),
            source_indices=source_indices.astype(np.int64),
            groups=groups,
            threshold=np.float32(threshold),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    keys = [
        "auroc", "auprc", "accuracy", "f1", "sensitivity", "specificity"
    ]
    summary = summarize_metrics(rows, keys)
    pd.DataFrame(rows).to_csv(
        output_dir / "fold_metrics.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(
        [{"metric": key, **value} for key, value in summary.items()]
    ).to_csv(output_dir / "summary.csv", index=False, float_format="%.8f")
    atomic_write_json(
        output_dir / "summary.json",
        {"folds": args.folds, "fold_results": rows, "mean_std": summary},
    )


def evaluate_ptb_from_image_to_signal(
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    cache = prepare_image_signal_cache(
        args.image_signal_h5,
        CACHE_DIR / "ptb_from_image_to_signal",
        args.cache_dir,
        force=args.force_image_signal_cache,
    )
    signals = cache["signals"]
    labels = cache["labels"]
    strat_folds = np.asarray(cache["strat_folds"])
    h5_source_indices = np.asarray(cache["h5_source_indices"])
    ptbxl_source_indices = np.asarray(cache["ptbxl_source_indices"])
    ecg_ids = np.asarray(cache["ecg_ids"])
    metadata = cache["metadata"]

    output_dir = args.result_root / "ptb_from_image_to_signal"
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_rows, per_class_rows = [], []
    for fold in args.folds:
        test_strat_fold = FOLD_SPLITS[fold]["test"]
        evaluation_indices = np.flatnonzero(
            strat_folds == test_strat_fold
        )
        if len(evaluation_indices) == 0:
            raise RuntimeError(
                f"No transformed ECGs for test strat_fold {test_strat_fold}."
            )
        model, checkpoint = load_fold_model(
            "multilabel", fold, args.model_root, device
        )
        dataset = ECGDataset(
            signals,
            labels,
            indices=evaluation_indices,
            mode="fixed",
        )
        loader = build_loader(
            dataset,
            args.batch_size,
            False,
            int(checkpoint["configuration"]["effective_seed"]) + 14_000,
            args.num_workers,
            device,
        )
        y_true, y_score, cache_indices = predict(model, loader, device)
        thresholds = np.asarray(
            checkpoint["thresholds"],
            dtype=np.float32,
        )
        metrics = multilabel_metrics(
            y_true,
            y_score,
            thresholds,
            LABELS,
        )
        fold_rows.append({
            "fold": fold,
            "test_strat_fold": test_strat_fold,
            "n_samples": metrics["n_samples"],
            "macro_auroc_23classes": metrics["macro_auroc"],
            "macro_f1_23classes": metrics["macro_f1"],
            "micro_f1_23classes": metrics["micro_f1"],
        })
        for row in metrics["per_class"]:
            per_class_rows.append({"fold": fold, **row})

        atomic_write_json(
            output_dir / f"fold{fold}.json",
            {
                "task": (
                    "PTB-XL image-to-signal 23-label held-out validation"
                ),
                "fold": fold,
                "test_strat_fold": test_strat_fold,
                "checkpoint": checkpoint["checkpoint_path"],
                "source_h5": str(args.image_signal_h5),
                "raw_h5_samples": metadata["raw_signal_shape"][0],
                "valid_h5_samples": metadata["valid_samples"],
                "excluded_all_zero_samples": (
                    metadata["excluded_all_zero_samples"]
                ),
                "fold_mapping_verified": True,
                "thresholds_source": "corresponding fold validation split",
                "metrics": metrics,
            },
        )
        pd.DataFrame(metrics["per_class"]).to_csv(
            output_dir / f"fold{fold}_per_class.csv",
            index=False,
            float_format="%.8f",
        )
        np.savez_compressed(
            output_dir / f"fold{fold}_predictions.npz",
            y_true=y_true.astype(np.uint8),
            y_score=y_score.astype(np.float32),
            cache_indices=cache_indices.astype(np.int64),
            source_indices=h5_source_indices[cache_indices].astype(np.int64),
            ptbxl_source_indices=ptbxl_source_indices[
                cache_indices
            ].astype(np.int64),
            ecg_ids=ecg_ids[cache_indices].astype(np.int64),
            strat_folds=strat_folds[cache_indices].astype(np.int8),
            thresholds=thresholds,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(
        output_dir / "fold_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    compact = [
        {
            "macro_auroc": row["macro_auroc_23classes"],
            "macro_f1": row["macro_f1_23classes"],
            "micro_f1": row["micro_f1_23classes"],
        }
        for row in fold_rows
    ]
    summary = summarize_metrics(
        compact,
        ["macro_auroc", "macro_f1", "micro_f1"],
    )
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(
        output_dir / "all_per_class_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    per_class_summary = dataframe_summary(
        per_class[per_class["auroc"].notna()],
        ["label_index", "label"],
        ["positive_samples", "auroc", "f1"],
    )
    per_class_summary.to_csv(
        output_dir / "per_class_summary.csv",
        index=False,
        float_format="%.8f",
    )
    pd.DataFrame(
        [{"metric": key, **value} for key, value in summary.items()]
    ).to_csv(output_dir / "summary.csv", index=False, float_format="%.8f")
    atomic_write_json(
        output_dir / "summary.json",
        {
            "folds": args.folds,
            "source_h5": str(args.image_signal_h5),
            "cache_metadata": metadata,
            "fold_results": fold_rows,
            "mean_std": summary,
            "per_class_mean_std": per_class_summary.to_dict(
                orient="records"
            ),
        },
    )


def evaluate_pm(args: argparse.Namespace, device: torch.device) -> None:
    signals, labels, records = prepare_pm_cache(
        args.pm_data_csv,
        CACHE_DIR / "pm",
        force=args.force_pm_cache,
    )
    output_dir = args.result_root / "PM"
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_rows, per_class_rows = [], []
    for fold in args.folds:
        model, checkpoint = load_fold_model(
            "multilabel", fold, args.model_root, device
        )
        dataset = ECGDataset(signals, labels, mode="fixed")
        loader = build_loader(
            dataset, args.batch_size, False,
            int(checkpoint["configuration"]["effective_seed"]) + 13_000,
            args.num_workers, device,
        )
        y_true, y_score, source_indices = predict(model, loader, device)
        thresholds = np.asarray(checkpoint["thresholds"], dtype=np.float32)
        metrics = multilabel_metrics(
            y_true,
            y_score,
            thresholds,
            LABELS,
            evaluated_indices=PM_EVALUATED_INDICES,
        )
        fold_rows.append({
            "fold": fold,
            "n_samples": metrics["n_samples"],
            "macro_auroc_20classes": metrics["macro_auroc"],
            "macro_f1_20classes": metrics["macro_f1"],
            "micro_f1_20classes": metrics["micro_f1"],
        })
        for row in metrics["per_class"]:
            per_class_rows.append({"fold": fold, **row})
        atomic_write_json(
            output_dir / f"fold{fold}.json",
            {
                "task": "PM-ECG-ID 20-label external validation",
                "fold": fold,
                "checkpoint": checkpoint["checkpoint_path"],
                "source_signal_samples": 700,
                "source_ptbxl_ecgs": int(records["ptb_ecg_id"].nunique()),
                "evaluated_labels": [
                    LABELS[index] for index in PM_EVALUATED_INDICES
                ],
                "excluded_from_macro_auroc": list(PM_EXCLUDED_LABELS),
                "metrics": metrics,
            },
        )
        pd.DataFrame(metrics["per_class"]).to_csv(
            output_dir / f"fold{fold}_per_class.csv",
            index=False,
            float_format="%.8f",
        )
        np.savez_compressed(
            output_dir / f"fold{fold}_predictions.npz",
            y_true=y_true.astype(np.uint8),
            y_score=y_score.astype(np.float32),
            source_indices=source_indices.astype(np.int64),
            thresholds=thresholds,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(
        output_dir / "fold_metrics.csv", index=False, float_format="%.8f"
    )
    metric_map = {
        "macro_auroc_20classes": "macro_auroc",
        "macro_f1_20classes": "macro_f1",
        "micro_f1_20classes": "micro_f1",
    }
    compact = [
        {
            metric_map[key]: row[key]
            for key in metric_map
        }
        for row in fold_rows
    ]
    summary = summarize_metrics(
        compact, ["macro_auroc", "macro_f1", "micro_f1"]
    )
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(
        output_dir / "all_per_class_metrics.csv",
        index=False,
        float_format="%.8f",
    )
    included = per_class[per_class["included_in_macro_auroc"]]
    per_class_summary = dataframe_summary(
        included,
        ["label_index", "label"],
        ["auroc", "f1"],
    )
    per_class_summary.to_csv(
        output_dir / "per_class_summary.csv",
        index=False,
        float_format="%.8f",
    )
    pd.DataFrame(
        [{"metric": key, **value} for key, value in summary.items()]
    ).to_csv(output_dir / "summary.csv", index=False, float_format="%.8f")
    atomic_write_json(
        output_dir / "summary.json",
        {
            "folds": args.folds,
            "excluded_from_macro_auroc": list(PM_EXCLUDED_LABELS),
            "evaluated_labels": [
                LABELS[index] for index in PM_EVALUATED_INDICES
            ],
            "fold_results": fold_rows,
            "mean_std": summary,
            "per_class_mean_std": per_class_summary.to_dict(orient="records"),
        },
    )


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Invalid loader settings.")
    device = resolve_device(args.device)
    print(f"Evaluation device: {device}")
    targets = (
        ("7layout", "af", "chaoyang", "pm", "ptb_from_image_to_signal")
        if args.target == "all"
        else (args.target,)
    )
    for target in targets:
        print(f"START_EVALUATION {target}", flush=True)
        if target == "7layout":
            evaluate_7layouts(args, device)
        elif target == "af":
            evaluate_af_ptbxl(args, device)
        elif target == "chaoyang":
            evaluate_chaoyang(args, device)
        elif target == "pm":
            evaluate_pm(args, device)
        elif target == "ptb_from_image_to_signal":
            evaluate_ptb_from_image_to_signal(args, device)
        print(f"COMPLETE_EVALUATION {target}", flush=True)


if __name__ == "__main__":
    main()
