"""Project constants for the BRITS ECG experiments."""

import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[3]
sys.path.append(str(_PROJECT / "src"))
import patchecg_paths as _paths

_ARCHIVE = _paths.ARCHIVE
_OUTPUT = _paths.OUTPUT / "baseline"
_PTBXL = _paths.PTBXL

ROOT = _OUTPUT / "brits"
SRC_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
MODEL_DIR = ROOT / "model"
LOG_DIR = ROOT / "log"
RESULT_DIR = ROOT / "result"

PTBXL_DIR = _PTBXL
OURS_SRC = _PROJECT / "src/models"
CHAOYANG_AF_6X2 = _paths.CHAOYANG / "chaoyan_AF_6x2.h5"
CHAOYANG_AF_12X1 = _paths.CHAOYANG / "chaoyan_AF_12x1.h5"
CHAOYANG_NAF = _paths.CHAOYANG / "chaoyan_NAF.h5"
PTB_FROM_IMAGE_TO_SIGNAL = _ARCHIVE / "ours/data/from_ours_pic_and_dig.h5"
PM_ROOT = _paths.PM_CSV.parent
PM_DATA_CSV = _paths.PM_CSV

LABELS = (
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

# Exact five-fold pairing used by the existing PatchECG experiments:
# validation/test = (1,2), (3,4), (5,6), (7,8), (9,10).
FOLD_SPLITS = {
    1: {"validation": 1, "test": 2},
    2: {"validation": 3, "test": 4},
    3: {"validation": 5, "test": 6},
    4: {"validation": 7, "test": 8},
    5: {"validation": 9, "test": 10},
}

LAYOUT_NAMES = {
    0: "3x4",
    1: "3x4_plus_II",
    2: "3x4_plus_II_plus_V1",
    3: "6x2",
    4: "6x2_plus_II",
    5: "12x1_complete",
    6: "mixed_random_0_to_5",
}

PM_EXCLUDED_LABELS = ("ILBBB", "SEHYP", "PMI")
PM_EXCLUDED_INDICES = tuple(LABEL_TO_INDEX[label] for label in PM_EXCLUDED_LABELS)
PM_EVALUATED_INDICES = tuple(
    index for index in range(len(LABELS))
    if index not in PM_EXCLUDED_INDICES
)

DEFAULT_SEED = 20260924
N_STEPS = 1000
N_FEATURES = 12
