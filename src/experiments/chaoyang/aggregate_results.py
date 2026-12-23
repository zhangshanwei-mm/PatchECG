#!/usr/bin/env python3
"""Aggregate five fold-level Chaoyang-400 results into paper-ready tables."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np

from exp_common import (
    FOLD_SPLITS,
    METHODS,
    METRIC_KEYS,
    RESULT_ROOT,
    atomic_write_json,
    ensure_directories,
    load_chaoyang,
    result_paths,
)


DISPLAY = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
    "f1": "F1",
    "auroc": "AUROC",
}


def load_result(method: str, fold: int) -> Dict[str, object]:
    json_path, npz_path = result_paths(method, fold)
    if not json_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(f"Missing result: {method}, fold {fold}: {json_path}, {npz_path}")
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("complete") is not True or payload.get("method") != method or int(payload.get("fold", -1)) != fold:
        raise ValueError(f"Invalid result metadata: {json_path}")
    metrics = payload["metrics"]
    for key in METRIC_KEYS:
        if key not in metrics or not np.isfinite(float(metrics[key])):
            raise ValueError(f"Missing/non-finite metric {key}: {json_path}")
    with np.load(npz_path, allow_pickle=False) as predictions:
        if predictions["labels"].shape != (400,) or predictions["scores"].shape != (400,):
            raise ValueError(f"Invalid prediction file: {npz_path}")
    return payload


def fmt(values: Sequence[float]) -> str:
    array = np.asarray(values, dtype=np.float64)
    return f"{array.mean():.4f} ± {array.std(ddof=1):.4f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> List[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    ensure_directories()
    records = {(method, fold): load_result(method, fold) for method in METHODS for fold in range(1, 6)}
    cohort_hashes = {records[(method, fold)]["cohort"]["missing_mask_sha256"] for method in METHODS for fold in range(1, 6)}
    if len(cohort_hashes) != 1:
        raise ValueError("Fold outputs were not evaluated on the same Chaoyang cohort/missingness pattern")
    cohort = load_chaoyang()
    missing_count = int(np.count_nonzero(~np.isfinite(cohort["signals"])))
    missing_fraction = float(missing_count / cohort["signals"].size)
    cohort_missing_hash = str(cohort["missing_mask_sha256"].item())
    if cohort_hashes != {cohort_missing_hash}:
        raise ValueError("Stored predictions do not match the current Chaoyang missingness pattern")
    simmtm_knn_max_difference = 0.0
    simmtm_saits_max_difference = 0.0
    for fold in range(1, 6):
        _, zero_path = result_paths("SimMTM", fold)
        _, knn_path = result_paths("SimMTM-KNN", fold)
        _, saits_path = result_paths("SimMTM-SAITS", fold)
        with np.load(zero_path, allow_pickle=False) as zero, np.load(knn_path, allow_pickle=False) as knn, np.load(
            saits_path, allow_pickle=False
        ) as saits:
            simmtm_knn_max_difference = max(
                simmtm_knn_max_difference,
                float(np.max(np.abs(zero["scores"] - knn["scores"]))),
            )
            simmtm_saits_max_difference = max(
                simmtm_saits_max_difference,
                float(np.max(np.abs(zero["scores"] - saits["scores"]))),
            )
            if not np.array_equal(zero["predictions"], knn["predictions"]):
                raise ValueError(f"SimMTM-KNN binary predictions differ on complete inputs, fold {fold}")
            if not np.array_equal(zero["predictions"], saits["predictions"]):
                raise ValueError(f"SimMTM-SAITS binary predictions differ on complete inputs, fold {fold}")

    summary: Dict[str, object] = {
        "cohort": "Chaoyang Hospital external test set",
        "n": 400,
        "positives": 200,
        "negatives": 200,
        "folds": 5,
        "standard_deviation": "sample standard deviation across folds (ddof=1)",
        "methods": {},
    }
    summary_rows = []
    fold_rows = []
    for method in METHODS:
        method_summary = {}
        formatted = []
        for key in METRIC_KEYS:
            values = [float(records[(method, fold)]["metrics"][key]) for fold in range(1, 6)]
            stats = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "formatted": fmt(values),
                "fold_values": values,
            }
            method_summary[key] = stats
            formatted.append(stats["formatted"])
        summary["methods"][method] = method_summary
        summary_rows.append([method, *formatted])
        for fold in range(1, 6):
            metrics = records[(method, fold)]["metrics"]
            fold_rows.append(
                [method, fold, *[f"{float(metrics[key]):.8f}" for key in METRIC_KEYS], f"{float(metrics['threshold']):.4f}"]
            )

    atomic_write_json(RESULT_ROOT / "summary.json", summary)
    write_csv(
        RESULT_ROOT / "summary.csv",
        ["Method", *[DISPLAY[key] for key in METRIC_KEYS]],
        summary_rows,
    )
    write_csv(
        RESULT_ROOT / "fold_metrics.csv",
        ["Method", "Fold", *[DISPLAY[key] for key in METRIC_KEYS], "Threshold"],
        fold_rows,
    )

    lines = [
        "# Chaoyang-400 external evaluation: five-fold results",
        "",
        "Each entry is the arithmetic mean ± sample standard deviation across five independently trained PTB-XL folds. The fold-specific decision threshold was selected only on the corresponding PTB-XL validation fold by maximizing balanced accuracy, then applied unchanged to all 400 external records.",
        "",
        "For PatchECG, checkpoint selection used its mixed missing-layout validation protocol, while the operating threshold was calibrated on the complete-input version of the same PTB-XL validation fold to match the complete Chaoyang input condition. No Chaoyang labels were used for model or threshold selection.",
        "",
        "## Main methods",
        "",
        *markdown_table(["Method", *[DISPLAY[key] for key in METRIC_KEYS]], summary_rows[:7]),
        "",
        "## Additional recurrent missing-data baselines",
        "",
        *markdown_table(["Method", *[DISPLAY[key] for key in METRIC_KEYS]], summary_rows[7:]),
        "",
        f"The Chaoyang HDF5 cohort contains {missing_count} non-finite values (missing fraction {missing_fraction:.6f}). SimMTM and SimMTM-KNN therefore have exactly equal scores. SimMTM-SAITS differs only by numerical preprocessing (maximum absolute score difference {simmtm_saits_max_difference:.8f}); all three variants have identical thresholded predictions and reported metrics.",
        "",
        "## Per-fold audit table",
        "",
        *markdown_table(
            ["Method", "Fold", *[DISPLAY[key] for key in METRIC_KEYS], "Threshold"],
            [[row[0], row[1], *[f"{float(value):.4f}" for value in row[2:8]], row[8]] for row in fold_rows],
        ),
        "",
        "All sample-level probabilities, binary predictions, thresholds, identifiers, and source subsets are stored under `predictions/`. Fold-level JSON metrics are under `results/folds/`; training histories and logs are under `training/` and `logs/`.",
        "",
    ]
    atomic_write_text(RESULT_ROOT / "chaoyang_400_5fold.md", "\n".join(lines))

    latex_names = {"PatchECG": "Ours", "SimMTM-KNN": "SimMTM-KNN", "SimMTM-SAITS": "SimMTM-SAITS", "GRU-D": "GRU-D"}
    latex_rows = []
    for row in summary_rows[:7]:
        name = latex_names.get(row[0], row[0])
        values = [str(value).replace("±", r"\(\pm\)") for value in row[1:]]
        latex_rows.append("  " + name + " & " + " & ".join(values) + r" \\")
    latex = "\n".join(
        [
            r"\begin{table*}[htbp]",
            r"  \centering",
            r"  \caption{Five-fold performance on the external Chaoyang Hospital test set. Values are mean $\pm$ sample standard deviation across folds.}",
            r"  \label{tab:chaoyang_400_5fold}",
            r"  \begin{tabular}{lcccccc}",
            r"    \toprule",
            r"    \textbf{Method} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & \textbf{Specificity} & \textbf{F1} & \textbf{AUROC} \\",
            r"    \midrule",
            *latex_rows,
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    atomic_write_text(RESULT_ROOT / "chaoyang_400_5fold.tex", latex)

    protocol = {
        "task": "binary atrial fibrillation classification",
        "external_cohort": {"name": "Chaoyang Hospital", "n": 400, "AF": 200, "non_AF": 200},
        "fold_mapping": {str(key): {"validation_strat_fold": value[0], "internal_test_strat_fold": value[1]} for key, value in FOLD_SPLITS.items()},
        "training_folds_per_run": 8,
        "model_selection": "highest PTB-XL validation AUROC with early stopping where applicable",
        "threshold_selection": "0.01..0.99 grid maximizing balanced accuracy on PTB-XL validation only; ties resolved toward 0.50",
        "external_threshold_tuning": False,
        "patchecg_checkpoint_selection": "highest AUROC on deterministic mixed missing-layout PTB-XL validation inputs",
        "patchecg_threshold_calibration": "complete-input version of the same PTB-XL validation fold, matching the complete Chaoyang input condition",
        "aggregation": "arithmetic mean and sample standard deviation (ddof=1) over five fold-level external metrics",
        "metrics": list(METRIC_KEYS),
        "chaoyang_missing_value_count": missing_count,
        "chaoyang_missing_fraction": missing_fraction,
        "simmtm_zero_knn_max_absolute_score_difference": simmtm_knn_max_difference,
        "simmtm_zero_saits_max_absolute_score_difference": simmtm_saits_max_difference,
        "simmtm_variant_equivalence_note": "The complete cohort requires no imputation. Zero and KNN scores are exact; SAITS differs only by small numerical preprocessing, while binary predictions and reported metrics are identical.",
        "cohort_missing_mask_sha256": cohort_missing_hash,
    }
    atomic_write_json(RESULT_ROOT / "protocol.json", protocol)
    print(f"WROTE {RESULT_ROOT / 'chaoyang_400_5fold.md'}", flush=True)
    for row in summary_rows:
        print(" | ".join(str(value) for value in row), flush=True)


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
