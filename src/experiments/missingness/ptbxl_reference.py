"""Check ECG order, patient separation and class coverage before evaluation."""
import csv
from pathlib import Path
import numpy as np

import patchecg_paths as paths

SIZES = (2138, 2130, 2129, 2129, 2158)
FOLDS = range(1, 6)
CACHE = paths.CACHE
PATIENT_CSV = paths.PTBXL / "ptbxl_database.csv"


def check(condition, description):
    if not condition:
        raise ValueError(str(description))


def rows_from(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_reference():
    from exp_common import LABELS
    ecgs = np.load(CACHE / "ecg_ids.npy").reshape(-1)
    folds = np.load(CACHE / "strat_folds.npy").reshape(-1)
    y = np.load(CACHE / "diagnostic_labels.npy")
    table = rows_from(PATIENT_CSV)
    patients = np.array([int(float(row["patient_id"])) for row in table])
    check(np.array_equal(ecgs, [int(row["ecg_id"]) for row in table]), "ECG ID order")
    check(np.array_equal(folds, [int(row["strat_fold"]) for row in table]), "fold order")
    check(len(np.unique(ecgs)) == len(ecgs) == len(y), "duplicate or missing ECGs")
    check(len(set(zip(patients, folds))) == len(set(patients)), "patient crossed folds")
    check(y.shape == (21799, 23) and np.isin(y, [0, 1]).all(), "diagnostic labels")
    eligible = y.sum(axis=1) > 0
    reference = {}
    counts = []
    for f in FOLDS:
        train = np.flatnonzero(eligible & ~np.isin(folds, [2*f - 1, 2*f]))
        test = np.flatnonzero(eligible & (folds == 2*f))
        check(len(test) == SIZES[f-1], "test size")
        reference[f] = (test, ecgs[test], y[test], patients[test])
        counts.append(dict(run=f, validation_fold=2*f-1, test_fold=2*f,
                           train_ecgs=len(train), test_ecgs=len(test),
                           train_patients=len(set(patients[train])), test_patients=len(set(patients[test])),
                           **{label: int(y[test, i].sum()) for i, label in enumerate(LABELS)}))
    return reference, counts, (ecgs, folds, y, patients)
