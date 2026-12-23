#!/usr/bin/env python3
"""Atomically promote one validation-selected Net1D candidate and PM outputs."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchecg_paths as paths

import argparse
import os
import shutil

import pandas as pd


ROOT = paths.OUTPUT / "training"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    return parser.parse_args()


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tuned.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    final_root = ROOT / "net1d_optimized"
    candidate_root = ROOT / ".net1d_tuning" / "candidates" / args.candidate
    evaluation_root = (
        ROOT / ".net1d_tuning" / "selected_pm" / args.candidate
    )

    copy_pairs = []
    for fold in range(1, 6):
        copy_pairs.extend(
            [
                (
                    candidate_root
                    / "net1d"
                    / "model"
                    / f"{fold}fold"
                    / "checkpoint_30.pth",
                    final_root / "model" / f"{fold}fold" / "checkpoint_30.pth",
                ),
                (
                    evaluation_root / "table" / f"sub_20classes_{fold}fold.csv",
                    final_root / "table" / f"sub_20classes_{fold}fold.csv",
                ),
                (
                    evaluation_root / "image" / f"sub_20classes_{fold}fold.png",
                    final_root / "image" / f"sub_20classes_{fold}fold.png",
                ),
            ]
        )

    missing = [str(source) for source, _ in copy_pairs if not source.is_file()]
    empty = [str(source) for source, _ in copy_pairs if source.is_file() and not source.stat().st_size]
    if missing or empty:
        raise FileNotFoundError(f"Missing={missing}; empty={empty}")

    for fold in range(1, 6):
        table = pd.read_csv(
            evaluation_root / "table" / f"sub_20classes_{fold}fold.csv"
        )
        if len(table) != 20:
            raise ValueError(f"Fold {fold} table has {len(table)} rows, expected 20.")
        if not table.select_dtypes(include="number").notna().all().all():
            raise ValueError(f"Fold {fold} table contains non-finite numeric output.")

    for source, destination in copy_pairs:
        atomic_copy(source, destination)
        if destination.stat().st_size != source.stat().st_size:
            raise IOError(f"Copy size mismatch: {source} -> {destination}")

    print(f"PROMOTED_NET1D_CANDIDATE={args.candidate}")


if __name__ == "__main__":
    main()
