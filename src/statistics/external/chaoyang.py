"""Chaoyang AF reassessment, paired ID-cluster and record bootstrap (Table 4)."""

from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("Ours", "ECGFounder", "SimMTM", "SimMTM-KNN", "SimMTM-SAITS",
           "Medformer", "TimeXer", "BRITS", "GRU-D")
METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "auroc")
B = 2000
SEED = 20261214


def require(condition, name):
    if not condition:
        raise ValueError(f"Unexpected Chaoyang input: {name}")


def cluster_ids(folder, sources, numbers):
    """Bare numbers repeat across files. Link using source and filename stem."""
    columns = ["文件路径", "文件名", "ID"]
    af = pd.read_csv(folder / "AF_200.csv", dtype=str, encoding="utf-8-sig", usecols=columns)
    naf = pd.read_csv(folder / "naf_0.csv", dtype=str, encoding="utf-8-sig", usecols=columns[1:])
    ids = np.empty(400, dtype=object)
    for group, data, expected in (
        ("AF_6x2", af[af["文件路径"].str.contains("6x2")], 100),
        ("AF_12x1", af[af["文件路径"].str.contains("12x1")], 100),
        ("NAF", naf, 200),
    ):
        lookup = data.set_index(data["文件名"].map(lambda s: int(Path(s).stem)))["ID"]
        mask = sources == f"chaoyan_{group}.h5"
        require(mask.sum() == len(lookup) == lookup.index.nunique() == expected
                and lookup.notna().all() and set(numbers[mask]) == set(lookup.index), group)
        is_af = np.flatnonzero(mask) < 200
        require(np.all(is_af == (group != "NAF")), "AF strata")
        ids[mask] = lookup.loc[numbers[mask]].str.strip().to_numpy()
    require((len(set(ids[:200])), len(set(ids[200:]))) == (145, 146), "ID groups")
    return ids.astype(str)


def weights(ids):
    """One observed row, followed by B cluster draws and B record draws."""
    panels = [np.ones((1, 400))]
    for seed, clustered in zip(np.random.SeedSequence(SEED).spawn(2), [True, False]):
        rng = np.random.default_rng(seed)
        halves = []
        for group in [ids[:200], ids[200:]]:
            codes = np.unique(group, return_inverse=True)[1] if clustered else np.arange(200)
            n = len(set(codes))
            counts = rng.multinomial(n, np.full(n, 1/n), size=B)
            w = counts[:, codes].astype(float)
            w *= 200 / w.sum(axis=1, keepdims=True)
            halves.append(w)
        panels.append(np.hstack(halves))
    return np.vstack(panels)


def compute(p, s, w):
    """Cases precede controls. Zero-denominator precision and F1 are defined as 0."""
    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > 0)

    wp, wn = w[:, :200], w[:, 200:]
    tp, fp = wp @ p[:200], wn @ p[200:]
    tn, fn = wn.sum(1) - fp, wp.sum(1) - tp
    pos, neg = s[:200, None], s[None, 200:]
    wins = (pos > neg).astype(float) + 0.5 * (pos == neg)
    auroc = ((wp @ wins) * wn).sum(axis=1) / (wp.sum(1) * wn.sum(1))
    return np.column_stack([(tp+tn)/w.sum(1), divide(tp, tp+fp), divide(tp, tp+fn),
                            divide(tn, tn+fp), divide(2*tp, 2*tp+fp+fn), auroc])


def holm(values):
    p = np.asarray(values, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def summarize(points, draws, spread):
    summaries, tests = [], []
    for method, values in draws.items():
        for k, metric in enumerate(METRICS):
            observed = points[method][k]
            v = values[:, k]
            low, high = np.percentile(v, [2.5, 97.5])
            constant = bool(np.ptp(v) < 1e-12)
            if constant:
                low = high = observed
            summaries.append(dict(method=method, metric=metric, n_ECG=400, n_fits=5, B=B,
                                  estimate=observed, fit_sd=spread[method][k], ci_low=low,
                                  ci_high=high, bootstrap_sd=v.std(ddof=1),
                                  constant_bootstrap=constant))
            if method == "Ours":
                continue
            d = points["Ours"][k] - observed
            ds = draws["Ours"][:, k] - v
            lo, hi = np.percentile(ds, [2.5, 97.5])
            require(np.ptp(ds) > 1e-12, f"{metric} {method} degenerate difference")
            # Include mathematical ties despite rounding of binary floating-point values.
            count = int(np.count_nonzero(np.abs(ds-d) >= abs(d)-1e-12))
            tests.append(dict(reference="Ours", comparator=method, metric=metric, B=B,
                              delta=d, ci_low=lo, ci_high=hi, exceedances=count,
                              p_raw=(count+1)/(B+1)))
    comparisons = pd.DataFrame(tests)
    comparisons["p_holm_8"] = comparisons.groupby("metric", sort=False).p_raw.transform(holm)
    comparisons["p_holm_48"] = holm(comparisons.p_raw)
    return pd.DataFrame(summaries), comparisons


def combined_table(metrics, comparisons):
    rows = []
    for method in METHODS:
        row = dict(method=method)
        for cell in metrics[metrics.method == method].itertuples():
            name = cell.metric
            row[name] = cell.estimate
            row[name + "_ci_low"] = cell.ci_low
            row[name + "_ci_high"] = cell.ci_high
        if method != "Ours":
            c = comparisons.loc[method]
            row.update(auroc_delta_ours_minus_method=c.delta, delta_ci_low=c.ci_low,
                       delta_ci_high=c.ci_high, auroc_p_raw=c.p_raw,
                       auroc_p_holm8=c.p_holm_8, auroc_p_holm48=c.p_holm_48)
        rows.append(row)
    return pd.DataFrame(rows)


def calculate(table, id_folder):
    with np.load(table / "Ours/fold1.npz", allow_pickle=False) as z:
        sources, numbers = z["sources"], z["numbers"].astype(int)
    require(sources.shape == numbers.shape == (400,), "record order")
    w = weights(cluster_ids(id_folder, sources, numbers))
    points, spread, primary, sensitivity = {}, {}, {}, {}
    for method in METHODS:
        fits = []
        for fold in range(1, 6):
            path = table / method / f"fold{fold}.npz"
            with np.load(path, allow_pickle=False) as z:
                require(np.array_equal(z["sources"], sources)
                        and np.array_equal(z["numbers"].astype(int), numbers)
                        and np.array_equal(z["labels"], np.repeat([1, 0], 200)), path)
                s, p = z["scores"].astype(float), z["predictions"]
                threshold = z["threshold"].item()
            require(s.shape == p.shape == (400,) and np.isfinite(s).all()
                    and s.min() >= 0 and s.max() <= 1 and np.isfinite(threshold)
                    and np.array_equal(s >= threshold, p), path)
            fits.append(compute(p.astype(int), s, w))
        array = np.stack(fits, axis=1)
        average = array.mean(axis=1)
        points[method] = average[0]
        spread[method] = array[0].std(axis=0, ddof=1)
        primary[method] = average[1:B+1]
        sensitivity[method] = average[B+1:]
        print(f"Chaoyang {table.name} {method}: AUROC {average[0, -1]:.6f}", flush=True)

    tables = {}
    for prefix, panel in [("", primary), ("record_sensitivity_", sensitivity)]:
        estimates, tests = summarize(points, panel, spread)
        tables[prefix + "Table4_metrics.csv"] = estimates
        tables[prefix + "Table4_comparisons.csv"] = tests
        if not prefix:
            auc = tests[tests.metric == "auroc"].reset_index(drop=True)
            tables["AUROC_vs_Ours.csv"] = auc
            tables["Table4.csv"] = combined_table(estimates, auc.set_index("comparator"))
    for k, name in enumerate(METRICS):
        tables[f"{name}_2000.csv"] = pd.DataFrame({
            "replicate": np.arange(1, B+1),
            **{method: values[:, k] for method, values in primary.items()}
        })
    return tables
