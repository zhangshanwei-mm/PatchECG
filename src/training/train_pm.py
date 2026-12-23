"""Reproduce a PM Net1D validation candidate on one predefined split."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchecg_paths as paths

CANDIDATES = {
    "baseline_raw": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler reference --loss focal --focal-gamma 2 --normalization none --encoder-dropout on --augmentation random --training-mask-rule any",
    "baseline_norm": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler reference --loss focal --focal-gamma 2 --normalization global --encoder-dropout on --augmentation random --training-mask-rule any",
    "consistent_raw": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss focal --focal-gamma 2 --normalization none --encoder-dropout on --augmentation random --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "consistent_norm": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss focal --focal-gamma 2 --normalization global --encoder-dropout on --augmentation random --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "mixed75_focal1_raw": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss focal --focal-gamma 1 --normalization none --encoder-dropout on --augmentation mixed --layout-probability 0.75 --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "mixed75_focal1_norm": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss focal --focal-gamma 1 --normalization global --encoder-dropout on --augmentation mixed --layout-probability 0.75 --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "mixed75_bce_raw": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss bce --normalization none --encoder-dropout on --augmentation mixed --layout-probability 0.75 --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "mixed75_bce_norm": "--learning-rate 1e-3 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss bce --normalization global --encoder-dropout on --augmentation mixed --layout-probability 0.75 --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "mixed75_nodrop_norm": "--learning-rate 5e-4 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss focal --focal-gamma 1 --normalization global --encoder-dropout off --augmentation mixed --layout-probability 0.75 --training-mask-rule all --classifier-dropout 0.1 --shuffle",
    "mixed75_weighted_bce_norm": "--learning-rate 5e-4 --weight-decay 1e-4 --optimizer adam --scheduler cosine --loss weighted_bce --max-pos-weight 10 --normalization global --encoder-dropout on --augmentation mixed --layout-probability 0.75 --training-mask-rule all --classifier-dropout 0.1 --shuffle",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, choices=range(1, 6), type=int)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--candidate", default="mixed75_weighted_bce_norm", choices=sorted(CANDIDATES))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    root = paths.OUTPUT / "training/.net1d_tuning/candidates" / args.candidate
    command = [
        sys.executable, "-B", str(Path(__file__).with_name("train_net1d_tuned.py")),
        "--fold", str(args.fold), "--cache-dir", str(args.cache_dir), "--output-root", str(root),
        "--epochs", "30", "--batch-size", "64", "--num-workers", "0", "--seed", "37",
        "--device", args.device, "--all-layout-validation", "--selection-only",
        "--experiment-name", args.candidate, *CANDIDATES[args.candidate].split()
    ]
    if args.smoke_test:
        command.append("--smoke-test")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
