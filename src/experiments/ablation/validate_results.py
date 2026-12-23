#!/usr/bin/env python3
"""Validate artifact completeness and independently recompute saved fold metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from experiment_config import CATEGORIES, ENCODERS, RESULT_DIR, ROOT, all_configs
from metrics_utils import compute_metrics
from runtime_utils import atomic_write_json, cache_environment


REQUIRED_FOLD_FILES = (
    "best_model.pt",
    "complete.json",
    "config.json",
    "cost.json",
    "history.csv",
    "metrics.json",
    "per_class_metrics.csv",
    "predictions.npz",
    "thresholds.csv",
)
REQUIRED_CONFIG_FILES = (
    "config_manifest.json",
    "fold_metrics.csv",
    "summary.csv",
    "paired_differences.csv",
    "per_class_summary.csv",
    "EXPERIMENT.md",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def close(left, right, tolerance=1e-7):
    return bool(np.isclose(float(left), float(right), atol=tolerance, rtol=tolerance))


def verify_fold(config, fold, errors: List[Dict[str, object]]) -> None:
    directory = config.result_dir / f"fold_{fold}"
    missing = [name for name in REQUIRED_FOLD_FILES if not (directory / name).exists()]
    if missing:
        errors.append({
            "type": "missing_fold_artifacts",
            "job_id": config.job_id,
            "fold": fold,
            "missing": missing,
        })
        return
    if config.encoder == "Net1D":
        try:
            checkpoint = torch.load(
                directory / "best_model.pt",
                map_location="cpu",
                weights_only=False,
            )
        except Exception as error:
            errors.append({
                "type": "unreadable_checkpoint",
                "job_id": config.job_id,
                "fold": fold,
                "error": f"{type(error).__name__}: {error}",
            })
            return
        expected_scope = "trainable_parameters_and_persistent_buffers"
        if (
            checkpoint.get("format_version") != 2
            or checkpoint.get("state_scope") != expected_scope
        ):
            errors.append({
                "type": "legacy_net1d_checkpoint",
                "job_id": config.job_id,
                "fold": fold,
                "format_version": checkpoint.get("format_version"),
                "state_scope": checkpoint.get("state_scope"),
            })
            return
        state = checkpoint.get("model_trainable_state")
        if not isinstance(state, dict):
            errors.append({
                "type": "invalid_checkpoint_state",
                "job_id": config.job_id,
                "fold": fold,
            })
            return
        buffer_keys = [
            name
            for name in state
            if name.endswith(".running_mean") or name.endswith(".running_var")
        ]
        if not buffer_keys:
            errors.append({
                "type": "missing_net1d_batchnorm_buffers",
                "job_id": config.job_id,
                "fold": fold,
            })
            return
        nonfinite = [
            name
            for name, value in state.items()
            if torch.is_tensor(value)
            and (torch.is_floating_point(value) or torch.is_complex(value))
            and not torch.isfinite(value).all()
        ]
        if nonfinite:
            errors.append({
                "type": "nonfinite_checkpoint_tensors",
                "job_id": config.job_id,
                "fold": fold,
                "tensors": nonfinite,
            })
            return

    predictions = np.load(directory / "predictions.npz", allow_pickle=False)
    for name in ("validation_scores", "test_scores", "thresholds"):
        if not np.isfinite(predictions[name]).all():
            errors.append({
                "type": "nonfinite_saved_predictions",
                "job_id": config.job_id,
                "fold": fold,
                "array": name,
            })
            return
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    validation_metrics, _ = compute_metrics(
        predictions["validation_labels"],
        predictions["validation_scores"],
        predictions["thresholds"],
    )
    test_metrics, _ = compute_metrics(
        predictions["test_labels"],
        predictions["test_scores"],
        predictions["thresholds"],
    )
    for split, recomputed in (("validation", validation_metrics), ("test", test_metrics)):
        for name, value in recomputed.items():
            saved_key = f"{split}_{name}"
            if not close(value, metrics[saved_key]):
                errors.append({
                    "type": "metric_mismatch",
                    "job_id": config.job_id,
                    "fold": fold,
                    "metric": saved_key,
                    "saved": metrics[saved_key],
                    "recomputed": value,
                })


def validate_aggregates(config, errors: List[Dict[str, object]]) -> None:
    path = config.result_dir / "fold_metrics.csv"
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 5:
        errors.append({
            "type": "aggregate_fold_count",
            "job_id": config.job_id,
            "observed": len(rows),
            "expected": 5,
        })
        return
    summary_path = config.result_dir / "summary.csv"
    with summary_path.open(encoding="utf-8", newline="") as handle:
        summary = {row["metric"]: row for row in csv.DictReader(handle)}
    for metric in (
        "validation_macro_auroc",
        "test_macro_auroc",
        "validation_macro_f1",
        "test_macro_f1",
    ):
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        expected_mean = float(np.mean(values))
        expected_std = float(np.std(values, ddof=1))
        if not close(summary[metric]["mean"], expected_mean):
            errors.append({
                "type": "aggregate_mean_mismatch",
                "job_id": config.job_id,
                "metric": metric,
                "saved": summary[metric]["mean"],
                "recomputed": expected_mean,
            })
        if not close(summary[metric]["std"], expected_std):
            errors.append({
                "type": "aggregate_std_mismatch",
                "job_id": config.job_id,
                "metric": metric,
                "saved": summary[metric]["std"],
                "recomputed": expected_std,
            })


def main() -> None:
    args = parse_args()
    cache_environment()
    errors: List[Dict[str, object]] = []
    missing_or_failed: List[Dict[str, object]] = []

    for category in CATEGORIES:
        for encoder in ENCODERS:
            path = RESULT_DIR / category / encoder / "EXPERIMENT.md"
            if not path.is_file():
                errors.append({
                    "type": "missing_category_experiment_document",
                    "path": str(path),
                })

    for config in all_configs():
        missing_config = [
            name for name in REQUIRED_CONFIG_FILES
            if not (config.result_dir / name).exists()
        ]
        if missing_config:
            errors.append({
                "type": "missing_config_artifacts",
                "job_id": config.job_id,
                "missing": missing_config,
            })
        completed = 0
        for fold in range(1, 6):
            directory = config.result_dir / f"fold_{fold}"
            if (directory / "complete.json").exists():
                completed += 1
                verify_fold(config, fold, errors)
            else:
                failure_path = directory / "failure.json"
                failure = (
                    json.loads(failure_path.read_text(encoding="utf-8"))
                    if failure_path.is_file()
                    else None
                )
                missing_or_failed.append({
                    "job_id": config.job_id,
                    "fold": fold,
                    "status": "failed" if failure else "missing",
                    "failure": failure,
                })
        if completed == 5:
            validate_aggregates(config, errors)

    if not (ROOT / "EXPERIMENTS.md").is_file():
        errors.append({
            "type": "missing_root_experiments_document",
            "path": str(ROOT / "EXPERIMENTS.md"),
        })
    integrity_path = ROOT / "state" / "integrity_report.json"
    integrity_status = (
        json.loads(integrity_path.read_text(encoding="utf-8"))
        if integrity_path.is_file()
        else None
    )
    if integrity_status and integrity_status.get("status") != "pass":
        errors.append({"type": "integrity_failure", "report": integrity_status})

    status = "pass"
    if errors or (missing_or_failed and not args.allow_incomplete):
        status = "fail"
    elif missing_or_failed:
        status = "incomplete"
    report = {
        "status": status,
        "requested_configurations": len(all_configs()),
        "requested_fold_artifacts": len(all_configs()) * 5,
        "missing_or_failed_count": len(missing_or_failed),
        "validation_error_count": len(errors),
        "missing_or_failed": missing_or_failed,
        "errors": errors,
        "markdown_provenance": (
            "All Markdown files are generated by summarize.py from metrics.json, "
            "cost.json, per_class_metrics.csv, and fold_metrics.csv."
        ),
        "integrity_report": integrity_status,
    }
    atomic_write_json(ROOT / "state" / "validation_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if status == "fail":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
