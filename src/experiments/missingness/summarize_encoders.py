"""Compare the three PatchEncoders on matched complete test splits and seven layouts."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


METHODS = ("projection", "net1d", "ecgfounder")
LAYOUTS = ("3x4", "3x4+II", "3x4+II+V1", "6x2", "6x2+II", "12x1", "Random")
SIZES = (2138, 2130, 2129, 2129, 2158)


def summarize(root):
    paired = {}
    result = []
    for method in METHODS:
        rows = []
        for fold, n in enumerate(SIZES, 1):
            file = root / "encoder_study" / method / f"fold{fold}.npz"
            with np.load(file, allow_pickle=False) as data:
                y, s = data["labels"], data["scores"]
                if y.shape != (n, 23) or s.shape != (7, n, 23) or not np.isfinite(s).all():
                    raise ValueError(f"Expected a complete 23-label test partition in {file}")
                for name in ("source_indices", "ecg_ids", "labels", "random_layout"):
                    current = data[name]
                    if not np.array_equal(paired.setdefault((fold, name), current), current):
                        raise ValueError(f"Mismatch in {file} for {name}")
                rows.append([roc_auc_score(y, scores, average="macro") for scores in s])
        for name, values in zip(LAYOUTS, np.asarray(rows).T):
            result.append([method, name, *values, values.mean(), values.std(ddof=1)])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.predictions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["encoder", "layout", "split1", "split2", "split3", "split4", "split5",
                         "mean_macro_auroc", "sample_sd"])
        writer.writerows(rows)
