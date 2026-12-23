#!/usr/bin/env python3
"""Shared configuration for the PTB-XL GRU-D baseline experiments."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[2]
sys.path.append(str(_PROJECT / "src"))
import patchecg_paths as _paths

_ARCHIVE = _paths.ARCHIVE
_OUTPUT = _paths.OUTPUT / "baseline"
_PTBXL = _paths.PTBXL
from typing import Dict, Tuple

ROOT_DIR = _OUTPUT / "grud"
PTBXL_DIR = _PTBXL
PM_DATA_CSV = _paths.PM_CSV
CHAOYANG_AF_6X2 = _paths.CHAOYANG / "chaoyan_AF_6x2.h5"
CHAOYANG_AF_12X1 = _paths.CHAOYANG / "chaoyan_AF_12x1.h5"
CHAOYANG_NAF = _paths.CHAOYANG / "chaoyan_NAF.h5"

CACHE_DIR = ROOT_DIR / "cache"
MODEL_DIR = ROOT_DIR / "model"
LOG_DIR = ROOT_DIR / "log"
RESULT_DIR = ROOT_DIR / "result"

LABELS: Tuple[str, ...] = (
    "NORM",
    "LAFB/LPFB",
    "IRBBB",
    "ILBBB",
    "CLBBB",
    "CRBBB",
    "_AVB",
    "IVCD",
    "WPW",
    "LVH",
    "RVH",
    "LAO/LAE",
    "RAO/RAE",
    "SEHYP",
    "AMI",
    "IMI",
    "LMI",
    "PMI",
    "ISCA",
    "ISCI",
    "ISC_",
    "STTC",
    "NST_",
)
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}

# This is the five-fold protocol used by the supplied PatchECG code. Each
# experiment fold uses eight PTB-XL strat_folds for training, one for validation,
# and one for testing.
FOLD_PAIRS: Dict[int, Tuple[int, int]] = {
    1: (2, 1),
    2: (4, 3),
    3: (6, 5),
    4: (8, 7),
    5: (10, 9),
}

EXPECTED_SUBCLASS_SPLIT_COUNTS = {
    1: (17111, 2139, 2138),
    2: (17108, 2150, 2130),
    3: (17124, 2135, 2129),
    4: (17125, 2134, 2129),
    5: (17084, 2146, 2158),
}

LAYOUT_NAMES = {
    0: "3x4",
    1: "3x4+II",
    2: "3x4+II+V1",
    3: "6x2",
    4: "6x2+II",
    5: "12x1",
    6: "random",
}

N_STEPS = 1000
N_FEATURES = 12
SAMPLING_RATE_HZ = 100


def ensure_inside_root(path: Path) -> Path:
    """Reject accidental writes outside this experiment directory."""
    resolved_root = ROOT_DIR.resolve()
    resolved = path.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(f"Output path must stay inside {resolved_root}: {resolved}")
    return resolved


def create_output_directories() -> None:
    """Create only the output directories authorized for this baseline."""
    directories = (
        CACHE_DIR,
        MODEL_DIR / "subclasses",
        MODEL_DIR / "AF",
        LOG_DIR,
        RESULT_DIR / "7layout",
        RESULT_DIR / "AF",
        RESULT_DIR / "chaoyang",
        RESULT_DIR / "PM",
    )
    for directory in directories:
        ensure_inside_root(directory).mkdir(parents=True, exist_ok=True)
