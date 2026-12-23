"""Compute Table 5 metrics from ordered model patches and clinician selections."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def compare(ranked, selected):
    """K equals the number of distinct clinician-selected patches on this image."""
    if not isinstance(ranked, list) or not isinstance(selected, list):
        raise ValueError("Expected two arrays of patch identifiers")
    if len(set(ranked)) != len(ranked) or len(set(selected)) != len(selected):
        raise ValueError("Duplicate patch identifier")
    k = len(selected)
    if k == 0 or k > len(ranked):
        raise ValueError("Require 0 < K <= number of ranked patches")
    a, b = set(ranked[:k]), set(selected)
    return 100 * len(a & b) / k, 100 * len(a & b) / len(a | b)


def summarize(rows):
    groups, seen = defaultdict(list), set()
    for row in rows:
        key = row["cohort"], row["reader"], row["case"]
        if key in seen:
            raise ValueError("Duplicate cohort, reader and case")
        seen.add(key)
        groups[key[:2]].append(compare(json.loads(row["ranked"]), json.loads(row["selected"])))
    for (cohort, reader), values in sorted(groups.items()):
        if len(values) < 2:
            raise ValueError("Sample SD requires at least two cases per reader and cohort")
        overlap, jaccard = zip(*values)
        yield [cohort, reader, len(values), mean(overlap), stdev(overlap), mean(jaccard), stdev(jaccard)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path,
                        help="CSV columns cohort,reader,case,ranked,selected. Last two are JSON arrays.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.annotations.open(encoding="utf-8-sig", newline="") as file:
        stats = list(summarize(csv.DictReader(file)))
    if not stats:
        raise ValueError("No annotations")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cohort", "reader", "n", "overlap_pct", "overlap_sd", "jsi_pct", "jsi_sd"])
        writer.writerows(stats)


if __name__ == "__main__":
    main()
