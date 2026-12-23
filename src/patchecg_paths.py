"""Shared paths. Source paths follow the checkout, artifacts live outside src."""
import os
from pathlib import Path


def env(key, default):
    return Path(os.environ.get("PATCHECG_" + key, default)).expanduser().resolve()


SRC = Path(__file__).resolve().parent
PROJECT = SRC.parent
MODELS = SRC / "models"
BASELINE = PROJECT / "baseline"
OUTPUT = env("OUTPUT", PROJECT / "runs")
ARCHIVE = env("ARCHIVE", PROJECT.parent)
PTBXL = env("PTBXL", ARCHIVE.parent / "data/2024cinc/ptb-xl/physionet.org/files/ptb-xl/1.0.3")
PM_CSV = env("PM_CSV", ARCHIVE / "data/pmcardio_ecg_image_database_extracted/data.csv")
CHAOYANG = env("CHAOYANG", ARCHIVE / "ours/data")
FOUNDER = env("FOUNDER", ARCHIVE.parent / "ECG_founder/ECGFounder-master/checkpoint")
CACHE = env("CACHE", OUTPUT / "baseline/brits/cache/ptbxl")
CHECKPOINTS = env("CHECKPOINTS", OUTPUT / "training")
BASELINE_MODELS = env("BASELINE_MODELS", OUTPUT / "baseline")
