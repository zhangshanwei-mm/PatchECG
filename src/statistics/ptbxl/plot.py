"""Plot Figures 5–8 from the paired PTB-XL bootstrap point tables."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

if __package__:
    from .bootstrap import CONDITIONS, METHODS, read_csv, require
else:
    from bootstrap import CONDITIONS, METHODS, read_csv, require


# Keep the order, markers and colors of the revised grouped plots.
ENCODER_ORDER = ("our-Projection", "our-Net1D", "our-ECGFounder", "SimMTM",
                 "SimMTM-KNN", "SimMTM-SAITS", "Medformer", "TimeXer", "BRITS", "GRU-D")
COLORS = {
    "Ours": "#76C4E2", "PatchECG-Net1D": "#76C4E2", "our-Projection": "#76C4E2",
    "our-Net1D": "#00A087", "our-ECGFounder": "#D55E00", "SimMTM": "#EA7A7A",
    "SimMTM-KNN": "#F5B6C2", "SimMTM-SAITS": "#EF2028", "Medformer": "#86C166",
    "TimeXer": "#2039D6", "BRITS": "#8F63B8", "GRU-D": "#E69F36",
}
X_LABEL = {5: "ECG layout", 6: "Spatially missing input (%)",
           7: "Number of missing leads", 8: "ECG layout"}
LAYOUT = {"with_II": "3 × 4 + II", "strict_3x4": "3 × 4"}
STYLE = {"font.family": "DejaVu Sans", "font.size": 18, "axes.labelsize": 20,
         "axes.linewidth": 1, "svg.fonttype": "none", "pdf.fonttype": 42}


def load_points(directory, figure):
    path = directory / f"figure{figure}_points.csv"
    expected = {(method, str(c)) for method in METHODS[figure] for c in CONDITIONS[figure]}
    if figure == 5:
        # Neither KNN nor SAITS has an imputation contrast on complete input.
        expected -= {("SimMTM-KNN", "12x1"), ("SimMTM-SAITS", "12x1")}
    points = {}
    for row in read_csv(path):
        key = row["method"], row["condition"]
        require(key in expected and key not in points, f"{path}: unexpected or duplicate {key}")
        require(int(row["B"]) == 2000, f"{path}: expected 2,000 replicates")
        mean, low, high = [float(row[c]) for c in ("mean", "ci95_low", "ci95_high")]
        require(0 <= low <= high <= 1 and 0 <= mean <= 1, f"{path}: invalid AUROC for {key}")
        points[key] = (mean, low, high)
    require(points.keys() == expected, f"{path}: missing {sorted(expected - points.keys())}")
    return points


def x_label(figure, condition):
    if figure == 5:
        return condition.replace("x", " × ").replace("+", " + ")
    if figure == 6:
        return condition + "%"
    return LAYOUT.get(condition, condition)


def draw(figure, points, conditions):
    encoders = figure in (6, 7)
    methods = ENCODER_ORDER if encoders else METHODS[figure]
    markers = "os*D^vpPXh" if encoders else "osD^vPXh"
    fig, ax = plt.subplots(figsize=(11.5, 7.05) if figure == 8 else (16, 7.8))
    fig.subplots_adjust(left=.13 if figure == 8 else .09, right=.985, bottom=.15, top=.805)
    values = []
    for method, marker, offset in zip(methods, markers, np.linspace(-.36, .36, len(methods))):
        indices = [i for i, c in enumerate(conditions) if (method, c) in points]
        x = np.asarray(indices) + offset
        mean, low, high = np.array([points[method, conditions[i]] for i in indices]).T
        values.extend([mean.min(), low.min(), high.max(), mean.max()])
        color = "#86E184" if not encoders and method == "Medformer" else COLORS[method]
        label = method.replace("our-", "PatchECG-")
        if method == "SimMTM" and figure != 8:
            label = "SimMTM (Zero-fill)"
        # Draw interval endpoints independently. A percentile CI can exclude its estimate.
        midpoint = (low + high) / 2
        artist = ax.errorbar(
            x, midpoint, yerr=np.stack((midpoint - low, high - midpoint)),
            fmt=marker, linestyle="none", ecolor=color, markerfacecolor=color,
            markeredgecolor="black", markeredgewidth=.7, elinewidth=1.8,
            markersize=9.4 if marker == "*" else (8.2 if figure == 8 else 7),
            capsize=4 if figure == 8 else 3, label=label, zorder=3,
        )
        artist.lines[0].set_ydata(mean)

    if figure == 8:
        span = max(.015, max(values) - min(values))
        step = min((.005, .01, .02, .025, .05, .1, .2), key=lambda v: abs(v - span/8))
        minimum = np.floor((min(values)-span*.06)/step) * step
        maximum = np.ceil((max(values)+span*.06)/step) * step
    else:
        step = .05
        lower, upper = {5: (.50, .90), 6: (.58, .92), 7: (.46, .92)}[figure]
        minimum = min(lower, np.floor((min(values)-.004)*100)/100)
        maximum = max(upper, np.ceil((max(values)+.004)*100)/100)
    ticks = np.arange(np.ceil(minimum/step - 1e-9), np.floor(maximum/step + 1e-9)+1) * step
    ax.set_yticks(ticks)
    ax.set_ylim(minimum, maximum)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xticks(range(len(conditions)), [x_label(figure, c) for c in conditions])
    ax.set_xlim((-.55, .55) if figure == 8 else (-.62, len(conditions)-.38))
    ax.set_xlabel(X_LABEL[figure], labelpad=10)
    ax.set_ylabel("Macro AUROC (95% bootstrap CI)", labelpad=10)
    ax.grid(axis="y", linestyle="--", linewidth=.85, alpha=.55)
    ax.set_axisbelow(True)
    for boundary in np.arange(.5, len(conditions)-.5):
        ax.axvline(boundary, color="#D9D9D9", lw=.55, alpha=.65, zorder=0)
    legend = fig.legend(loc="upper center", bbox_to_anchor=(.5, .985),
                        ncol=len(methods)//2, fontsize=16, columnspacing=1.,
                        handletextpad=.35, handlelength=1.1)
    fig.canvas.draw()
    require(legend.get_window_extent().y0 > ax.get_window_extent().y1, "Legend overlaps axes")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="bootstrap.py output directory")
    parser.add_argument("--output", type=Path, required=True, help="New or empty plot directory")
    parser.add_argument("--figures", nargs="+", type=int, choices=sorted(METHODS),
                        default=sorted(METHODS))
    parser.add_argument("--formats", nargs="+", choices=("pdf", "svg", "png"),
                        default=["pdf", "png"])
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be new or empty")
    inputs = {f: load_points(args.input, f) for f in args.figures}
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for figure, points in inputs.items():
            levels = [str(c) for c in CONDITIONS[figure]]
            groups = [[level] for level in levels] if figure == 8 else [levels]
            for conditions in groups:
                stem = f"figure{figure}" + ("_" + conditions[0] if figure == 8 else "")
                fig = draw(figure, points, conditions)
                for suffix in dict.fromkeys(args.formats):
                    path = args.output / f"{stem}.{suffix}"
                    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.15)
                    print(path, flush=True)
                plt.close(fig)


if __name__ == "__main__":
    main()
