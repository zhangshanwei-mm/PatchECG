"""Recompute the revised PTB-XL comparisons from fixed, paired classifier scores."""

import argparse
import csv
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


SEED = 20261214
FOLDS = range(1, 6)
FOLD_SIZE = (2138, 2130, 2129, 2129, 2158)
CONTROLS = ("Medformer", "SimMTM", "SimMTM-KNN", "SimMTM-SAITS", "TimeXer", "BRITS", "GRU-D")
ENCODERS = ("our-Projection", "our-Net1D", "our-ECGFounder")
METHODS = {5: ("PatchECG-Net1D",) + CONTROLS, 6: ENCODERS + CONTROLS,
           7: ENCODERS + CONTROLS, 8: ("Ours",) + CONTROLS}
CONDITIONS = {5: ("3x4", "3x4+II", "3x4+II+V1", "6x2", "6x2+II", "12x1", "Random"),
              6: tuple(range(10, 81, 10)), 7: tuple(range(1, 12)),
              8: ("with_II", "strict_3x4")}
REFERENCE = {5: "PatchECG-Net1D", 6: "our-ECGFounder", 7: "our-ECGFounder", 8: "Ours"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_database(path):
    rows = read_csv(path)
    ids = np.array([int(row["ecg_id"]) for row in rows])
    patients = np.array([int(float(row["patient_id"])) for row in rows])
    folds = np.array([int(row["strat_fold"]) for row in rows])
    require(len(set(ids)) == len(ids), "Duplicate ECG ID in PTB-XL metadata")
    require(len(set(zip(patients, folds))) == len(set(patients)), "Patient crossed partitions")
    return ids, patients, folds


def cluster_weights(fold, patients, labels, replicates):
    """Preserve the draw order and the rare-label strata of the revised analyses."""
    unique, inverse = np.unique(patients, return_inverse=True)
    positives = np.zeros((len(unique), labels.shape[1]), np.uint8)
    np.maximum.at(positives, inverse, labels)
    rare = positives.sum(axis=0) < 15
    _, groups = np.unique(positives[:, rare], axis=0, return_inverse=True)
    groups = groups.ravel()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, fold]))
    frequency = np.empty((replicates, len(unique)), np.uint16)
    for group, size in enumerate(np.bincount(groups)):
        selected = np.flatnonzero(groups == group)
        frequency[:, selected] = rng.multinomial(int(size), np.full(size, 1.0 / size), size=replicates)
    # Column zero in the resulting AUROCs is the observed estimate.
    weights = np.ones((replicates + 1, len(patients)), dtype=np.uint16)
    weights[1:] = frequency[:, inverse]
    return weights


def build_kernel(directory, threads):
    """Compile the original weighted rank kernel in a private temporary directory."""
    library = Path(directory) / "rank.so"
    os.environ["OMP_NUM_THREADS"] = str(threads)
    subprocess.run(["g++", "-std=c++17", "-fopenmp", "-O3", "-fPIC", "-shared",
                    str(Path(__file__).with_name("rank.cpp")), "-o", str(library)], check=True)
    lib = ct.CDLL(str(library))
    lib.omp_set_num_threads.argtypes = [ct.c_int]
    lib.omp_set_num_threads.restype = None
    lib.omp_set_num_threads(threads)
    fn = lib.auc_many
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
    fn.restype = None

    def macro_auc(labels, scores, weights):
        y = np.ascontiguousarray(labels.T, dtype=np.uint8)
        x = np.ascontiguousarray(scores.T, dtype=np.float32)
        w = np.ascontiguousarray(weights, dtype=np.uint16)
        classes, records = y.shape
        require(x.shape == y.shape and w.shape[1] == records and np.isfinite(x).all(),
                "Scores and labels must match and be finite")
        out = np.empty((classes, len(w)), np.float64)
        fn(records, classes, len(w), y.ctypes.data, x.ctypes.data, w.ctypes.data, out.ctypes.data)
        require(np.isfinite(out).all(), "Undefined AUROC in a resample")
        return out.mean(axis=0)

    return macro_auc


def prediction_files(folder, figure, fold):
    for method in METHODS[figure]:
        root = folder / "result" / method
        if figure == 8:
            for mode in CONDITIONS[8]:
                yield method, mode, root / mode / f"fold{fold}.npz"
        else:
            yield method, None, root / f"fold{fold}.npz"


def iter_scores(path, figure, method, mode, fold, database, identity, design):
    """Verify record order, labels, layout assignments and masks before pairing."""
    ids, patients, strat_folds = database
    with np.load(path, allow_pickle=False) as data:
        indices = data["source_indices"]
        keys = data["ecg_ids"]
        labels = data["labels"]
        n = FOLD_SIZE[fold - 1]
        require(indices.shape == keys.shape == (n,) and len(set(keys)) == n and
                indices.dtype.kind in "iu" and indices.min() >= 0 and indices.max() < len(ids) and
                np.array_equal(ids[indices], keys) and np.all(strat_folds[indices] == 2 * fold),
                f"ECG or partition mismatch in {path}")
        require(labels.shape == (n, 23) and np.isin(labels, [0, 1]).all() and
                np.all(labels.sum(1) > 0), f"Invalid diagnostic labels in {path}")
        if not identity:
            identity.update(indices=indices, labels=labels, patients=patients[indices])
        require(np.array_equal(indices, identity["indices"]) and np.array_equal(labels, identity["labels"]),
                f"Unpaired records or labels in {path}")

        levels = CONDITIONS[figure]
        if figure == 5:
            signature = data["random_layout"]
            require(signature.shape == (n,) and np.isin(signature, range(6)).all(),
                    f"Invalid random layouts in {path}")
        elif figure in (6, 7):
            key = "percent" if figure == 6 else "missing_leads"
            signature = data["mask_sha256"]
            require(np.array_equal(data[key], levels) and signature.shape == (len(levels),),
                    f"Invalid condition order in {path}")
        if figure != 8:
            require(np.array_equal(signature, design.setdefault("signature", signature)),
                    f"Different masks or layout assignments in {path}")
        else:
            levels = (mode,)

        scores = data["scores"]
        if figure == 8:
            scores = scores[None]
        require(scores.dtype == np.float32 and scores.shape == (len(levels), n, 23),
                f"Unexpected score dimensions or type in {path}")
        for level, matrix in zip(levels, scores):
            if level == "12x1" and method in ("SimMTM-KNN", "SimMTM-SAITS"):
                continue  # Complete input has no imputation contrast.
            yield level, matrix


def bootstrap(args, database, kernel):
    estimates = {figure: {} for figure in args.figures}
    metadata = []
    for fold in FOLDS:
        # A single set of patient weights for all methods, levels and figures.
        identity = {}
        weights = None
        for figure in args.figures:
            folder = figure_folder(args.predictions, figure)
            design = {}
            for method, mode, path in prediction_files(folder, figure, fold):
                for level, scores in iter_scores(path, figure, method, mode, fold, database, identity, design):
                    if weights is None:
                        patients = identity["patients"]
                        weights = cluster_weights(fold, patients, identity["labels"], args.replicates)
                        metadata.append(dict(fold=fold, records=len(patients), patients=len(set(patients)),
                                             seed=SEED, B=args.replicates,
                                             weight_sha256=hashlib.sha256(weights.tobytes()).hexdigest()))
                    values = kernel(identity["labels"], scores, weights)
                    estimates[figure].setdefault((level, method), []).append(values)
            print(f"Fold {fold}/5, Figure {figure} complete", flush=True)
    require(sum(row["patients"] for row in metadata) == 9271, "Unexpected test patient count")
    return estimates, metadata


def figure_folder(root, figure):
    return root / ("Figure7_with_SAITS" if figure == 7 else f"Figure{figure}")


def holm(rows):
    bound = 0.0
    for index, row in enumerate(sorted(rows, key=lambda x: x["p_raw"])):
        bound = min(1.0, max(bound, row["p_raw"] * (len(rows) - index)))
        row.update(p_holm=bound, holm_n=len(rows))


def contrast(level, reference, method, a, b):
    delta = a - b
    low, high = np.quantile(delta[1:], [0.025, 0.975])
    hits = int((np.abs(delta[1:] - delta[0]) >= abs(delta[0])).sum())
    return dict(condition=level, reference=reference, comparator=method,
                reference_mean=a[0], comparator_mean=b[0], delta=delta[0],
                ci95_low=low, ci95_high=high, extreme_count=hits,
                B=len(delta) - 1, p_raw=(hits + 1) / len(delta))


def summarize(figure, estimates):
    points, pairs = [], []
    reference = REFERENCE[figure]
    for level in CONDITIONS[figure]:
        family = []
        ref = np.mean(estimates[level, reference], axis=0)
        for method in METHODS[figure]:
            if (level, method) not in estimates:
                continue
            matrix = np.stack(estimates[level, method])
            average = matrix.mean(axis=0)
            low, high = np.quantile(average[1:], [0.025, 0.975])
            points.append(dict(condition=level, method=method, mean=average[0], ci95_low=low, ci95_high=high,
                               B=len(average) - 1, **{f"fold{f}": matrix[f - 1, 0] for f in FOLDS}))
            if method != reference:
                family.append(contrast(level, reference, method, ref, average))
        if figure == 8:
            holm(family)  # Separate main and sensitivity families.
        pairs.extend(family)
    if figure != 8:
        holm(pairs)
    return points, pairs


def check_archive(folder, figure, points, pairs, metadata):
    paths = {
        5: ("layout", "03_reassessment_54.csv", "04_paired_47.csv"),
        6: ("missing_percent", "reassessment_80.csv", "reassessment_72_vs_ECGFounder.csv"),
        7: ("missing_leads", "reassessment_points.csv", "reassessment_vs_ECGFounder.csv"),
        8: (None, "reassessment_points.csv", "reassessment_vs_Ours.csv"),
    }
    field, point_file, pair_file = paths[figure]
    weights = read_csv(folder / "method/resampling.csv")
    require([row["weight_sha256"] for row in metadata] == [row["weight_sha256"] for row in weights],
            f"Figure {figure}: resampling hash mismatch")
    aliases = {"comparator": "baseline", "comparator_mean": "baseline_mean",
               "extreme_count": "extreme", "p_holm": "p_holm47"} if figure == 5 else {}
    max_error = 0.0
    for filename, rows, key in [(point_file, points, "method"), (pair_file, pairs, "comparator")]:
        originals = {}
        for mode in (CONDITIONS[8] if figure == 8 else ("",)):
            base = folder / "table" / ("strict_3x4" if mode == "strict_3x4" else "")
            for row in read_csv(base / filename):
                originals[row[field] if field else mode, row[aliases.get(key, key)]] = row
        require(len(rows) == len(originals), f"Unexpected row count for {filename}")
        for row in rows:
            index = str(row["condition"]), row[key]
            original = originals.pop(index)
            for column, value in row.items():
                if column in ("condition", key) or (figure == 5 and column == "holm_n"):
                    continue
                target = original[aliases.get(column, column)]
                if isinstance(value, str):
                    require(value == target, f"{filename}: {index} {column} mismatch")
                else:
                    error = abs(value - float(target))
                    require(error < 1e-12, f"{filename}: {index} {column} differs by {error}")
                    max_error = max(max_error, error)
    print(f"Figure {figure}: weights and tables verified, maximum absolute error {max_error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="SimMTM1000 directory")
    parser.add_argument("--database", type=Path, required=True, help="PTB-XL 1.0.3 ptbxl_database.csv")
    parser.add_argument("--output", type=Path, required=True, help="New or empty aggregate output directory")
    parser.add_argument("--figures", nargs="+", type=int, choices=sorted(METHODS), default=sorted(METHODS))
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Check against archived revised tables")
    args = parser.parse_args()
    if len(args.figures) != len(set(args.figures)) or args.replicates < 1 or args.threads < 1:
        parser.error("Select each figure once and supply positive replicate and thread counts")
    if args.check and args.replicates != 2000:
        parser.error("--check requires the original 2,000 replicates")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be new or empty")
    database = load_database(args.database)
    with tempfile.TemporaryDirectory(prefix="ptbxl-kernel-") as tmp:
        estimates, metadata = bootstrap(args, database, build_kernel(tmp, args.threads))
    tables = {f: summarize(f, values) for f, values in estimates.items()}
    if args.check:
        for figure, (points, pairs) in tables.items():
            check_archive(figure_folder(args.predictions, figure), figure, points, pairs, metadata)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "resampling.csv", metadata)
    for figure, (points, pairs) in tables.items():
        write_csv(args.output / f"figure{figure}_points.csv", points)
        write_csv(args.output / f"figure{figure}_comparisons.csv", pairs)
        print(f"Figure {figure}: {len(points)} estimates, {len(pairs)} comparisons")


if __name__ == "__main__":
    main()
