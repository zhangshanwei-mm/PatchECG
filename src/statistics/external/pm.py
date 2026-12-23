"""PM-ECG-ID, 20-class paired patient-weighted bootstrap (Table 3)."""

import numpy as np
import pandas as pd

B = 2000
SEED = 20261213
METHODS = ("Ours", "TimeXer", "Medformer", "SimMTM-Zero", "SimMTM-KNN",
           "SimMTM-SAITS", "BRITS", "GRU-D", "CeZIS-ConvNeXt", "DSAIL-EfficientNet-B5")
IMAGES = METHODS[-2:]
LABELS = ("NORM LAFB/LPFB IRBBB ILBBB CLBBB CRBBB _AVB IVCD WPW LVH RVH LAO/LAE "
          "RAO/RAE SEHYP AMI IMI LMI PMI ISCA ISCI ISC_ STTC NST_").split()
ACTIVE = [i for i, name in enumerate(LABELS) if name not in ("ILBBB", "SEHYP", "PMI")]


def require(condition, name):
    if not condition:
        raise ValueError(f"Unexpected PM input: {name}")


def registry(metadata, ptbxl):
    """Match versions and images to the same ordered set of patient clusters."""
    images = pd.read_csv(metadata).sort_values("row_id").reset_index(drop=True)
    patients = pd.read_csv(ptbxl, usecols=["ecg_id", "patient_id"]).set_index("ecg_id")
    ids = images.ptb_ecg_id.map(patients.patient_id)
    require(ids.notna().all() and ids.nunique() == 97, "patient linkage")
    images["cluster"] = pd.factorize(ids, sort=True)[0]
    require(len(images) == images.row_id.nunique() == images.image_relative_path.nunique()
            == 6600, "image keys")
    require(images.ptb_ecg_id.nunique() == 100 and images.signal_key.nunique() ==
            images.pmcardio_ecg_id.nunique() == 700, "source ECGs")
    signals = (images.sort_values(["ptb_ecg_id", "signal_key", "row_id"])
               .drop_duplicates("signal_key").reset_index(drop=True))
    require(signals.groupby("ptb_ecg_id").size().eq(7).all(), "versions per ECG")
    cols = ["diag_" + v.strip("_").replace("/", "_") for v in LABELS]
    require(images[cols].isin([0, 1]).all().all(), "nonbinary labels")
    require(np.flatnonzero(signals[cols].sum().to_numpy()).tolist() == ACTIVE, "active labels")
    key = ["signal_key", "ptb_ecg_id", "cluster"] + cols
    aligned = signals.set_index("pmcardio_ecg_id").loc[images.pmcardio_ecg_id]
    require(images[key].reset_index(drop=True).equals(aligned[key].reset_index(drop=True)),
            "image-to-signal mapping")
    return signals, images, cols


def signal_scores(base, method, signals, cols):
    """Align each fit to signal keys, using native index conventions where needed."""
    expected = signals[cols].to_numpy()
    fits = []
    folder = base / "table" / method
    if method == "BRITS":
        records = pd.read_csv(base / "method/BRITS/cache/pm/records.csv")
        require(len(records) == records.signal_key.nunique() == 700, "BRITS order")
    for k in range(1, 6):
        if method == "BRITS":
            with np.load(folder / f"PM/fold{k}_predictions.npz", allow_pickle=False) as z:
                order = z["source_indices"]
                require(np.array_equal(np.sort(order), np.arange(700)), "BRITS indices")
                keys = records.signal_key.to_numpy()[order]
                ids = records.ptb_ecg_id.to_numpy()[order]
                scores, labels = z["y_score"], z["y_true"]
        elif method == "GRU-D":
            # Same sort and de-duplication as validate_and_select_pm_rows.
            with np.load(folder / f"PM/fold{k}/predictions.npz", allow_pickle=False) as z:
                order = z["sample_indices"]
                require(np.array_equal(np.sort(order), np.arange(700)), "GRU-D indices")
                keys = signals.signal_key.to_numpy()[order]
                ids = z["ptb_ecg_id"]
                scores, labels = z["scores"], z["labels"]
        else:
            with np.load(folder / f"fold{k}_predictions.npz", allow_pickle=False) as z:
                keys, ids = z["signal_key"], z["ptb_ecg_id"]
                scores, labels = z["scores"], z["labels"]
                require(z["classes"].tolist() == LABELS, f"{method} class order")
        require(scores.shape == labels.shape == (700, 23) and np.isfinite(scores).all(),
                f"{method} fit {k} scores")
        order = pd.Index(keys).get_indexer(signals.signal_key)
        require(len(keys) == 700 and (order >= 0).all()
                and np.array_equal(ids[order], signals.ptb_ecg_id)
                and np.array_equal(labels[order], expected), f"{method} fit {k} keys or labels")
        fits.append(scores[order][:, ACTIVE])
    return np.stack(fits)


def image_scores(base, method, images, cols):
    file = base / "table" / method / "PM/image_predictions.csv"
    raw = pd.read_csv(file, float_precision="round_trip").sort_values("row_id")
    for name in ("row_id", "image_relative_path", "pmcardio_ecg_id", "ptb_ecg_id"):
        require(np.array_equal(raw[name], images[name]), f"{method} {name}")
    suffixes = [name.replace("/", "_") for name in LABELS]
    targets = raw[["true_" + name for name in suffixes]].to_numpy()
    require(np.array_equal(targets, images[cols]), f"{method} labels")
    scores = raw[["score_" + suffixes[i] for i in ACTIVE]].to_numpy(dtype=np.float32)
    require(np.isfinite(scores).all(), f"{method} scores")
    return scores[None, :, :]


def auc_draws(y, score, cluster, weights):
    """Count concordant pairs by patient, awarding half credit to tied scores."""
    n = weights.shape[1]
    values, index = np.unique(score, return_inverse=True)
    negative = np.zeros((len(values), n))
    pos = y == 1
    np.add.at(negative, (index[~pos], cluster[~pos]), 1.0)
    below = np.cumsum(negative, axis=0) - 0.5 * negative
    concordance = np.zeros((n, n))
    np.add.at(concordance, cluster[pos], below[index[pos]])
    npos = np.bincount(cluster[pos], minlength=n)
    nneg = negative.sum(axis=0)
    return ((weights @ concordance) * weights).sum(axis=1) / (
        (weights @ npos) * (weights @ nneg)
    )


def calculate(base, metadata, ptbxl):
    signals, images, cols = registry(metadata, ptbxl)
    n = signals.cluster.nunique()
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[0])
    weights = rng.exponential(size=(B, n))
    weights *= n / weights.sum(axis=1, keepdims=True)
    weights = np.vstack([np.ones(n), weights])
    rows, draws, differences = [], {}, {}
    for method in METHODS:
        image = method in IMAGES
        source = images if image else signals
        fits = (image_scores if image else signal_scores)(base, method, source, cols)
        y = source[cols].to_numpy()[:, ACTIVE]
        c = source.cluster.to_numpy()
        matrix = np.stack([
            np.column_stack([auc_draws(y[:, k], fit[:, k], c, weights)
                             for k in range(len(ACTIVE))]) for fit in fits
        ])
        require(np.isfinite(matrix).all(), f"{method} AUC")
        mean = matrix.mean(axis=0).mean(axis=1)
        point = mean[0]
        draws[method] = boot = mean[1:]
        low, high = np.percentile(boot, [2.5, 97.5])
        row = dict(method=method, unit="image" if image else "signal", n=len(y), patients=n,
                   fits=len(fits), B=B, auroc=point, ci_low=low, ci_high=high,
                   bootstrap_sd=boot.std(ddof=1))
        if method != "Ours":
            delta = rows[0]["auroc"] - point
            differences[method] = diff = draws["Ours"] - boot
            k = int(np.count_nonzero(np.abs(diff - delta) >= abs(delta)))
            lo, hi = np.percentile(diff, [2.5, 97.5])
            row.update(delta=delta, delta_ci_low=lo, delta_ci_high=hi, k=k, p_raw=(k+1)/(B+1))
        rows.append(row)
        print(f"PM {method}: {point:.6f} ({low:.6f}, {high:.6f})", flush=True)

    running = 0
    for rank, row in enumerate(sorted(rows[1:], key=lambda item: item["k"])):
        running = min(B+1, max(running, (len(rows)-1-rank)*(row["k"]+1)))
        row.update(p_holm=running/(B+1), holm_lt_05=running/(B+1) < 0.05)
    replicate = np.arange(1, B+1)
    return {
        "Table3.csv": pd.DataFrame(rows),
        "AUROC_2000.csv": pd.DataFrame({"replicate": replicate, **draws}),
        "Ours_differences_2000.csv": pd.DataFrame({"replicate": replicate, **differences}),
    }
