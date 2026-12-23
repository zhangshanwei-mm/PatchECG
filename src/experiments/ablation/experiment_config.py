#!/usr/bin/env python3
"""Central, immutable experiment matrix for the PatchECG ablation study."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import patchecg_paths as paths

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Tuple


ROOT = paths.OUTPUT / "ablation"
CODE_DIR = Path(__file__).resolve().parent
LOG_DIR = ROOT / "log"
RESULT_DIR = ROOT / "result"
CACHE_DIR = ROOT / "cache"
SMOKE_DIR = ROOT / "smoke"

REFERENCE_SRC = paths.MODELS
PTBXL_DIR = paths.PTBXL
FOUNDER_SRC = paths.MODELS / "ecgfounder/PatchEncoder/src"
FOUNDER_CHECKPOINT = paths.FOUNDER / "1_lead_ECGFounder.pth"

LABELS: Tuple[str, ...] = (
    "NORM", "LAFB/LPFB", "IRBBB", "ILBBB", "CLBBB", "CRBBB",
    "_AVB", "IVCD", "WPW", "LVH", "RVH", "LAO/LAE", "RAO/RAE",
    "SEHYP", "AMI", "IMI", "LMI", "PMI", "ISCA", "ISCI", "ISC_",
    "STTC", "NST_",
)

# (validation strat_fold, test strat_fold), exactly as specified by the study.
FOLD_PAIRS: Dict[int, Tuple[int, int]] = {
    1: (1, 2),
    2: (3, 4),
    3: (5, 6),
    4: (7, 8),
    5: (9, 10),
}

EXPECTED_SPLIT_COUNTS: Dict[int, Tuple[int, int, int]] = {
    1: (17111, 2139, 2138),
    2: (17108, 2150, 2130),
    3: (17124, 2135, 2129),
    4: (17125, 2134, 2129),
    5: (17084, 2146, 2158),
}

ENCODERS: Tuple[str, ...] = ("Projection", "Net1D", "ECGFounder")
CATEGORIES: Tuple[str, ...] = ("P", "S3", "Transformer", "D")

BASE_SEED = 20260923
MAX_EPOCHS = 30
EFFECTIVE_BATCH_SIZE = 64
MICRO_BATCH_SIZE = 32
GRAD_ACCUMULATION_STEPS = EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE
EVAL_BATCH_SIZE = 32
NUM_WORKERS = 0
EARLY_STOPPING_PATIENCE = 0  # Disabled to preserve the reference 30-epoch schedule.
NONINFERIORITY_MARGIN = 0.01

BASELINE = {
    "patch_size": 64,
    "s3_layers": 3,
    "s3_multiplier": 2,
    "transformer_depth": 3,
    "attention_heads": 8,
    "embedding_dim": 768,
}


@dataclass(frozen=True)
class ExperimentConfig:
    category: str
    encoder: str
    name: str
    study_axis: str
    study_value: int
    patch_size: int = BASELINE["patch_size"]
    s3_layers: int = BASELINE["s3_layers"]
    s3_multiplier: int = BASELINE["s3_multiplier"]
    transformer_depth: int = BASELINE["transformer_depth"]
    attention_heads: int = BASELINE["attention_heads"]
    embedding_dim: int = BASELINE["embedding_dim"]

    @property
    def job_id(self) -> str:
        return f"{self.category}/{self.encoder}/{self.name}"

    @property
    def result_dir(self) -> Path:
        return RESULT_DIR / self.category / self.encoder / self.name

    @property
    def log_dir(self) -> Path:
        return LOG_DIR / self.category / self.encoder / self.name

    @property
    def signature(self) -> Tuple[object, ...]:
        return (
            self.encoder,
            self.patch_size,
            self.s3_layers,
            self.s3_multiplier,
            self.transformer_depth,
            self.attention_heads,
            self.embedding_dim,
        )

    @property
    def is_baseline(self) -> bool:
        return all(getattr(self, key) == value for key, value in BASELINE.items())

    @property
    def number_of_patches(self) -> int:
        return 1024 // self.patch_size

    @property
    def requested_segments(self) -> List[int]:
        segments: List[int] = []
        current = 4
        for _ in range(self.s3_layers):
            segments.append(current)
            current = max(1, int(current * self.s3_multiplier))
        return segments

    def as_dict(self) -> Dict[str, object]:
        result = asdict(self)
        result.update(
            {
                "job_id": self.job_id,
                "number_of_patches": self.number_of_patches,
                "requested_segments": self.requested_segments,
                "is_baseline": self.is_baseline,
            }
        )
        return result


def _configs_for_encoder(encoder: str) -> Iterable[ExperimentConfig]:
    for patch_size in (32, 64, 128, 256):
        yield ExperimentConfig(
            category="P",
            encoder=encoder,
            name=f"P{patch_size}",
            study_axis="patch_size",
            study_value=patch_size,
            patch_size=patch_size,
        )

    for layers in (0, 1, 2, 3, 4):
        yield ExperimentConfig(
            category="S3",
            encoder=encoder,
            name=f"layers_L{layers}_R2",
            study_axis="s3_layers",
            study_value=layers,
            s3_layers=layers,
            s3_multiplier=2,
        )
    for multiplier in (1, 2, 4):
        yield ExperimentConfig(
            category="S3",
            encoder=encoder,
            name=f"ratio_L3_R{multiplier}",
            study_axis="s3_multiplier",
            study_value=multiplier,
            s3_layers=3,
            s3_multiplier=multiplier,
        )

    for depth in (1, 2, 3, 4, 6):
        yield ExperimentConfig(
            category="Transformer",
            encoder=encoder,
            name=f"depth_{depth}_heads8",
            study_axis="transformer_depth",
            study_value=depth,
            transformer_depth=depth,
            attention_heads=8,
        )
    for heads in (2, 4, 8, 12):
        yield ExperimentConfig(
            category="Transformer",
            encoder=encoder,
            name=f"heads_{heads}_depth3",
            study_axis="attention_heads",
            study_value=heads,
            transformer_depth=3,
            attention_heads=heads,
        )

    for embedding_dim in (128, 256, 512, 768):
        yield ExperimentConfig(
            category="D",
            encoder=encoder,
            name=f"D{embedding_dim}",
            study_axis="embedding_dim",
            study_value=embedding_dim,
            embedding_dim=embedding_dim,
        )


def all_configs() -> List[ExperimentConfig]:
    return [config for encoder in ENCODERS for config in _configs_for_encoder(encoder)]


def canonical_by_signature() -> Dict[Tuple[object, ...], ExperimentConfig]:
    result: Dict[Tuple[object, ...], ExperimentConfig] = {}
    configs = all_configs()
    # The P=64 directory is the canonical location for the shared baseline.
    configs.sort(
        key=lambda cfg: (
            not (cfg.category == "P" and cfg.name == "P64"),
            cfg.job_id,
        )
    )
    for config in configs:
        result.setdefault(config.signature, config)
    return result


def canonical_configs() -> List[ExperimentConfig]:
    return sorted(canonical_by_signature().values(), key=lambda cfg: cfg.job_id)


def aliases() -> Dict[str, str]:
    canonical = canonical_by_signature()
    return {
        config.job_id: canonical[config.signature].job_id
        for config in all_configs()
        if canonical[config.signature].job_id != config.job_id
    }


def config_by_job_id(job_id: str) -> ExperimentConfig:
    matches = [config for config in all_configs() if config.job_id == job_id]
    if len(matches) != 1:
        raise KeyError(f"Unknown or ambiguous job id: {job_id!r}")
    return matches[0]


def canonical_config(config: ExperimentConfig) -> ExperimentConfig:
    return canonical_by_signature()[config.signature]


def optimizer_settings(encoder: str) -> Tuple[float, float]:
    if encoder == "Projection":
        return 1e-4, 1e-5
    if encoder == "Net1D":
        return 1e-3, 1e-4
    if encoder == "ECGFounder":
        return 1e-4, 1e-4
    raise ValueError(f"Unsupported encoder: {encoder}")


def validate_matrix() -> None:
    configs = all_configs()
    expected = len(ENCODERS) * (4 + 8 + 9 + 4)
    if len(configs) != expected:
        raise AssertionError(f"Expected {expected} requested configs, found {len(configs)}")
    if len(canonical_configs()) != len(ENCODERS) * 20:
        raise AssertionError("Expected 20 unique model signatures per encoder")
    for config in configs:
        if 1024 % config.patch_size:
            raise AssertionError(f"Patch size does not divide 1024: {config}")
        if config.embedding_dim % config.attention_heads:
            raise AssertionError(f"D is not divisible by heads: {config}")


validate_matrix()
