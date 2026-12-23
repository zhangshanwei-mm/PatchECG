#!/usr/bin/env python3
"""Print validation-only rankings for Net1D tuning checkpoints."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchecg_paths as paths

import argparse
import collections
import json

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epoch", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    pattern = f"*/net1d/model/*fold/checkpoint_{args.epoch}.pth"
    for path in sorted(args.root.glob(pattern)):
        checkpoint = torch.load(path, map_location="cpu")
        config = checkpoint.get("training_config", {})
        layout_scores = checkpoint.get(
            "validation_layout_macro_aurocs_20classes", []
        )
        rows.append(
            {
                "experiment": config.get("experiment_name", path.parts[-5]),
                "fold": int(checkpoint["fold"]),
                "validation_macro_auroc_20classes": float(
                    checkpoint["validation_macro_auroc_20classes"]
                ),
                "fixed_validation_macro_auroc_20classes": float(
                    checkpoint["fixed_validation_macro_auroc_20classes"]
                ),
                "minimum_layout_auroc_20classes": float(
                    np.min(layout_scores)
                ),
                "layout_aurocs_20classes": [float(x) for x in layout_scores],
                "checkpoint": str(path.resolve()),
            }
        )

    if not rows:
        raise FileNotFoundError(
            f"No checkpoint_{args.epoch}.pth files found below {args.root}"
        )
    rows.sort(
        key=lambda row: (
            row["validation_macro_auroc_20classes"],
            row["minimum_layout_auroc_20classes"],
        ),
        reverse=True,
    )
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["experiment"]].append(row)
    aggregate = []
    for experiment, experiment_rows in grouped.items():
        scores = np.asarray(
            [
                row["validation_macro_auroc_20classes"]
                for row in experiment_rows
            ],
            dtype=np.float64,
        )
        worst_layout_scores = np.asarray(
            [row["minimum_layout_auroc_20classes"] for row in experiment_rows],
            dtype=np.float64,
        )
        aggregate.append(
            {
                "experiment": experiment,
                "folds": sorted(row["fold"] for row in experiment_rows),
                "fold_count": len(experiment_rows),
                "mean_validation_macro_auroc_20classes": float(scores.mean()),
                "sample_sd_validation_macro_auroc_20classes": (
                    float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
                ),
                "mean_worst_layout_auroc_20classes": float(
                    worst_layout_scores.mean()
                ),
            }
        )
    aggregate.sort(
        key=lambda row: (
            row["mean_validation_macro_auroc_20classes"],
            row["mean_worst_layout_auroc_20classes"],
        ),
        reverse=True,
    )
    print(
        json.dumps(
            {"aggregate_ranking": aggregate, "checkpoints": rows},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
