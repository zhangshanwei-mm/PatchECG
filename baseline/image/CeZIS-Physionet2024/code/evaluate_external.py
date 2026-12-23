#!/usr/bin/env python3
"""External image-only validation for the CeZIS and DSAIL-Nyeri models.

The script is intentionally self-contained so that a copy can live in each
model repository under code/. It evaluates every Chaoyang image and every PM
image listed in data.csv, saves image-level predictions, and additionally
aggregates PM predictions by subject/ECG ID.

Both public checkpoints have 11 native PhysioNet Challenge 2024 outputs. The
PM dataset has the 23 PTB-XL diagnostic subclasses used by the reference code.
For transparent compatibility, this script projects the native diagnostic
scores to the 23 subclasses through their parent groups; it never claims that
the public heads were trained as genuine 23-output classifiers.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    jaccard_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import convnext_tiny
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


NATIVE_CLASSES = [
    "NORM",
    "Acute MI",
    "Old MI",
    "STTC",
    "CD",
    "HYP",
    "PAC",
    "PVC",
    "AFIB/AFL",
    "TACHY",
    "BRADY",
]

# Exact order in src/models/code_v5_eval.py.
SUBCLASS_CLASSES = [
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
]

SUBCLASS_COLUMNS = [
    "diag_NORM",
    "diag_LAFB_LPFB",
    "diag_IRBBB",
    "diag_ILBBB",
    "diag_CLBBB",
    "diag_CRBBB",
    "diag_AVB",
    "diag_IVCD",
    "diag_WPW",
    "diag_LVH",
    "diag_RVH",
    "diag_LAO_LAE",
    "diag_RAO_RAE",
    "diag_SEHYP",
    "diag_AMI",
    "diag_IMI",
    "diag_LMI",
    "diag_PMI",
    "diag_ISCA",
    "diag_ISCI",
    "diag_ISC",
    "diag_STTC",
    "diag_NST",
]

# Each entry gives the native output indices used for the projected score.
# MI has two native outputs, so max(Acute MI, Old MI) is used.
SUBCLASS_NATIVE_INDICES = [
    (0,),
    (4,), (4,), (4,), (4,), (4,), (4,), (4,), (4,),
    (5,), (5,), (5,), (5,), (5,),
    (1, 2), (1, 2), (1, 2), (1, 2),
    (3,), (3,), (3,), (3,), (3,),
]

import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[4]
sys.path.append(str(_PROJECT / "src"))
import patchecg_paths as _paths

_ARCHIVE = _paths.ARCHIVE
_OUTPUT = _paths.OUTPUT / "baseline"
_PTBXL = _paths.PTBXL

DEFAULT_CHAOYANG = _ARCHIVE / "data/chaoyang/image_csv"
DEFAULT_PM_CSV = _paths.PM_CSV
DEFAULT_DEPS = _ARCHIVE / "other-baseline/image/temp/python_deps"



def slug(label: str) -> str:
    out = label.replace("/", "_").replace(" ", "_")
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in out)


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def setup_logging(log_dir: Path, model_name: str) -> Tuple[logging.Logger, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"external_evaluation_{model_name}_{stamp}.log"
    logger = logging.getLogger(f"external_eval.{model_name}.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path


class ECGImageDataset(Dataset):
    def __init__(self, paths: Sequence[str], model_name: str):
        self.paths = list(paths)
        self.model_name = model_name
        self.dsail_transform = transforms.Compose(
            [
                transforms.Resize((550, 711)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def _cezis_image(image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {image.size}")
        resized_height = max(1, int(round(height * 600.0 / width)))
        # imgaug's interpolation='area' is approximated by PIL BOX for downsampling.
        resample = Image.Resampling.BOX if width > 600 else Image.Resampling.BILINEAR
        image = image.resize((600, resized_height), resample=resample)
        # The paper and training code use a 600 x 512 white canvas.
        canvas = Image.new("RGB", (600, 512), (255, 255, 255))
        canvas.paste(image, (0, 0))
        return TF.to_tensor(canvas)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            if self.model_name == "cezis":
                tensor = self._cezis_image(image)
            else:
                tensor = self.dsail_transform(image)
        return tensor, index


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class CombinedPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x: torch.Tensor):
        return self.avgpool(x), self.maxpool(x)


class CeZISClassifier(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.ln_avgp = LayerNorm2d((768,))
        self.ln_mp = LayerNorm2d((768,))
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(2 * 768, n_classes)

    def forward(self, x):
        x_avgp, x_mp = x
        x_avgp = self.ln_avgp(x_avgp)
        x_mp = self.ln_mp(x_mp)
        return self.linear(self.flatten(torch.cat([x_avgp, x_mp], dim=1)))


class CeZISDxNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.convnext = convnext_tiny(weights=None, stochastic_depth_prob=0.1)
        self.convnext.avgpool = CombinedPool()
        self.convnext.classifier = CeZISClassifier(11)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convnext(x)


class CeZISRotationNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.convnext = convnext_tiny(weights=None, stochastic_depth_prob=0.1)
        self.convnext.classifier[2] = nn.Linear(768, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convnext(x)


def load_state(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
    except Exception:
        # Older checkpoints can require the legacy unpickler.
        return torch.load(path, map_location=device, weights_only=False)


def load_cezis_split(folder: Path, prefix: str, device: torch.device):
    state_a = load_state(folder / f"{prefix}_A.h5", device)
    state_b = load_state(folder / f"{prefix}_B.h5", device)
    return {**state_a, **state_b}


class CeZISModel:
    name = "cezis"
    threshold = 0.5
    preprocessing = (
        "RGB; resize width to 600 px preserving aspect ratio; place on a white "
        "600x512 canvas; ImageNet normalization; five-model rotation estimate "
        "followed by inverse rotation; average five ConvNeXt-Tiny classifiers"
    )
    checkpoint_scope = (
        "The repository publicly provides five split pretrained/dx checkpoints and five rotation checkpoints. "
        "It does not provide the fine-tuned model/weights0.h5 through weights4.h5 files that team_code.py can blend at inference. "
        "This evaluation therefore averages the five complete public pretrained/dx classifiers and must not be presented as the unavailable fine-tuned Challenge ensemble."
    )

    def __init__(self, repo_root: Path, device: torch.device, logger: logging.Logger):
        self.device = device
        self.logger = logger
        self.rot_models: List[nn.Module] = []
        self.dx_models: List[nn.Module] = []
        for fold in range(5):
            prefix = f"weights{fold}"
            rot = CeZISRotationNetwork().to(device)
            rot.load_state_dict(load_cezis_split(repo_root / "pretrained" / "rotation", prefix, device), strict=True)
            rot.eval()
            self.rot_models.append(rot)

            dx = CeZISDxNetwork().to(device)
            dx.load_state_dict(load_cezis_split(repo_root / "pretrained" / "dx", prefix, device), strict=True)
            dx.eval()
            self.dx_models.append(dx)
        self.logger.info("Loaded 5 CeZIS rotation and 5 diagnostic ConvNeXt-Tiny checkpoints")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _normalize(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.mean) / self.std

    @torch.inference_mode()
    def predict_batch(self, raw_images: torch.Tensor, amp: bool = False) -> torch.Tensor:
        raw_images = raw_images.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp and self.device.type == "cuda",
        ):
            rot_input = self._normalize(raw_images)
            angle_normalized = torch.stack(
                [model(rot_input).squeeze(1) for model in self.rot_models], dim=0
            ).mean(dim=0)
        angles = torch.round(30.0 * angle_normalized.float()).to(torch.int64)

        corrected = []
        for image, angle in zip(raw_images, angles):
            corrected.append(
                TF.rotate(
                    image,
                    angle=-float(angle.item()),
                    interpolation=InterpolationMode.BILINEAR,
                    expand=False,
                    fill=[0.0, 0.0, 0.0],
                )
            )
        corrected_batch = torch.stack(corrected, dim=0)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp and self.device.type == "cuda",
        ):
            dx_input = self._normalize(corrected_batch)
            scores = torch.stack(
                [torch.sigmoid(model(dx_input)) for model in self.dx_models], dim=0
            ).mean(dim=0)
        return scores.float().cpu()


class DSAILPhysionetCNN(nn.Module):
    def __init__(self, timm_module):
        super().__init__()
        efficientnet = timm_module.create_model("efficientnet_b5", pretrained=False)
        self.model = nn.Sequential(*list(efficientnet.children())[:-2])
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2048, 11),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.model(x))


class DSAILModel:
    name = "dsail"
    threshold = 0.6
    preprocessing = "RGB; torchvision Resize to 550x711; tensor normalization mean=std=0.5"
    checkpoint_scope = (
        "model_weights_0.pth through model_weights_9.pth are checkpoints saved after training epochs 0 through 9, not ten cross-validation folds. "
        "The official model/classification_model.pth is byte-identical to model_weights_9.pth; this evaluation uses that official final checkpoint."
    )

    def __init__(
        self,
        repo_root: Path,
        device: torch.device,
        logger: logging.Logger,
        dependency_path: Path,
    ):
        if dependency_path.exists():
            sys.path.insert(0, str(dependency_path))
        import timm

        self.device = device
        self.logger = logger
        self.model = DSAILPhysionetCNN(timm).to(device)
        checkpoint = repo_root / "model" / "classification_model.pth"
        state = load_state(checkpoint, device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.logger.info("Loaded official DSAIL-Nyeri EfficientNet-B5 classification_model.pth")

    @torch.inference_mode()
    def predict_batch(self, images: torch.Tensor, amp: bool = False) -> torch.Tensor:
        images = images.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=amp and self.device.type == "cuda",
        ):
            scores = self.model(images)
        return scores.float().cpu()


def predict_paths(
    model,
    paths: Sequence[str],
    batch_size: int,
    workers: int,
    amp: bool,
    logger: logging.Logger,
) -> np.ndarray:
    dataset = ECGImageDataset(paths, model.name)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=model.device.type == "cuda",
        persistent_workers=workers > 0,
    )
    scores = np.zeros((len(paths), len(NATIVE_CLASSES)), dtype=np.float32)
    done = 0
    for batch_idx, (images, indices) in enumerate(loader):
        batch_scores = model.predict_batch(images, amp=amp).numpy()
        scores[indices.numpy()] = batch_scores
        done += len(indices)
        if batch_idx == 0 or done == len(paths) or batch_idx % 20 == 0:
            logger.info("Inference progress: %d/%d images", done, len(paths))
    return scores


def safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores)) if np.unique(y_true).size == 2 else float("nan")


def safe_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(average_precision_score(y_true, scores)) if np.sum(y_true) > 0 else float("nan")


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    y_pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true)),
        "negatives": int(len(y_true) - np.sum(y_true)),
        "threshold": float(threshold),
        "auroc": safe_roc_auc(y_true, scores),
        "auprc": safe_auprc(y_true, scores),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def multilabel_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    labels: Sequence[str],
    threshold: float,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    y_pred = (scores >= threshold).astype(np.int64)
    rows = []
    for index, label in enumerate(labels):
        row = {"class_index": index, "class": label}
        row.update(binary_metrics(y_true[:, index], scores[:, index], threshold))
        rows.append(row)
    per_class = pd.DataFrame(rows)
    metric_names = ["auroc", "auprc", "accuracy", "sensitivity", "specificity", "precision", "f1"]
    summary: Dict[str, float] = {
        f"macro_{name}": float(np.nanmean(per_class[name].to_numpy(dtype=float)))
        for name in metric_names
    }
    flattened = binary_metrics(y_true.ravel(), scores.ravel(), threshold)
    summary.update({f"micro_{key}": value for key, value in flattened.items() if key not in {"n", "positives", "negatives", "threshold"}})
    summary.update(
        {
            "n_instances": int(y_true.shape[0]),
            "n_classes": int(y_true.shape[1]),
            "threshold": float(threshold),
            "f1_samples": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
            "jaccard_samples": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)),
            "hamming_loss": float(hamming_loss(y_true, y_pred)),
            "exact_match_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        }
    )
    return per_class, summary


def add_native_columns(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> None:
    for index, label in enumerate(NATIVE_CLASSES):
        name = slug(label)
        frame[f"native_score_{name}"] = scores[:, index]
        frame[f"native_pred_{name}"] = (scores[:, index] >= threshold).astype(np.int8)


def project_subclass_scores(native_scores: np.ndarray) -> np.ndarray:
    projected = np.zeros((len(native_scores), len(SUBCLASS_CLASSES)), dtype=np.float32)
    for column, indices in enumerate(SUBCLASS_NATIVE_INDICES):
        projected[:, column] = np.max(native_scores[:, list(indices)], axis=1)
    return projected


def append_subclass_columns(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> None:
    for index, label in enumerate(SUBCLASS_CLASSES):
        name = slug(label)
        frame[f"true_{name}"] = y_true[:, index].astype(np.int8)
        frame[f"score_{name}"] = scores[:, index]
        frame[f"pred_{name}"] = (scores[:, index] >= threshold).astype(np.int8)


def evaluate_chaoyang(
    model,
    chaoyang_root: Path,
    output_dir: Path,
    batch_size: int,
    workers: int,
    amp: bool,
    max_images: int | None,
    logger: logging.Logger,
) -> Dict:
    rows = []
    groups = [("af_12x1", 1), ("af_6x2", 1), ("naf", 0)]
    extensions = {".jpg", ".jpeg", ".png"}
    for group, label in groups:
        for path in sorted((chaoyang_root / group).iterdir()):
            if path.is_file() and path.suffix.lower() in extensions:
                rows.append(
                    {
                        "image_path": str(path),
                        "image_name": path.name,
                        "record_id": f"{group}/{path.stem}",
                        "subgroup": group,
                        "true_AF": label,
                    }
                )
    if max_images is not None:
        rows = rows[:max_images]
    if not rows:
        raise FileNotFoundError(f"No Chaoyang images found under {chaoyang_root}")
    frame = pd.DataFrame(rows)
    logger.info("Chaoyang: evaluating %d images", len(frame))
    native_scores = predict_paths(model, frame["image_path"].tolist(), batch_size, workers, amp, logger)
    af_scores = native_scores[:, NATIVE_CLASSES.index("AFIB/AFL")]
    frame["score_AF"] = af_scores
    y_true = frame["true_AF"].to_numpy(dtype=np.int64)
    metrics = {
        "n": int(len(y_true)),
        "positives": int(np.sum(y_true)),
        "negatives": int(len(y_true) - np.sum(y_true)),
        "auroc": safe_roc_auc(y_true, af_scores),
    }
    group_summary = (
        frame.groupby("subgroup", sort=False)
        .agg(
            n=("true_AF", "size"),
            true_AF=("true_AF", "first"),
            mean_AF_score=("score_AF", "mean"),
        )
        .reset_index()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "image_predictions.csv", index=False)
    group_summary.to_csv(output_dir / "subgroup_summary.csv", index=False)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(json_ready(metrics), handle, ensure_ascii=False, indent=2)
    logger.info("Chaoyang threshold-free AUROC=%.6f", metrics["auroc"])
    return {"metrics": metrics, "subgroup_summary": group_summary.to_dict(orient="records")}


def aggregate_pm_subjects(
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    projected_scores: np.ndarray,
    native_scores: np.ndarray,
    threshold: float,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    subject_ids = metadata["pmcardio_ecg_id"].astype(str).to_numpy()
    unique_subjects = pd.unique(subject_ids)
    output_rows = []
    subject_true = []
    subject_scores = []
    subject_native = []
    for subject in unique_subjects:
        indices = np.flatnonzero(subject_ids == subject)
        subject_true.append(np.max(y_true[indices], axis=0))
        subject_scores.append(np.mean(projected_scores[indices], axis=0))
        subject_native.append(np.mean(native_scores[indices], axis=0))
        output_rows.append(
            {
                "pmcardio_ecg_id": subject,
                "ptb_ecg_id": metadata.iloc[indices[0]].get("ptb_ecg_id", ""),
                "n_images": int(len(indices)),
            }
        )
    frame = pd.DataFrame(output_rows)
    y_subject = np.asarray(subject_true, dtype=np.int64)
    scores_subject = np.asarray(subject_scores, dtype=np.float32)
    native_subject = np.asarray(subject_native, dtype=np.float32)
    add_native_columns(frame, native_subject, threshold)
    append_subclass_columns(frame, y_subject, scores_subject, threshold)
    return frame, y_subject, scores_subject


def evaluate_pm(
    model,
    pm_csv: Path,
    output_dir: Path,
    batch_size: int,
    workers: int,
    amp: bool,
    max_images: int | None,
    logger: logging.Logger,
) -> Dict:
    source = pd.read_csv(pm_csv)
    missing_columns = [column for column in ["image_file_path", "pmcardio_ecg_id", *SUBCLASS_COLUMNS] if column not in source]
    if missing_columns:
        raise KeyError(f"PM data.csv is missing required columns: {missing_columns}")
    if max_images is not None:
        source = source.iloc[:max_images].copy()
    paths = source["image_file_path"].astype(str).tolist()
    missing_paths = [path for path in paths if not Path(path).is_file()]
    if missing_paths:
        raise FileNotFoundError(f"{len(missing_paths)} PM image paths are missing; first: {missing_paths[0]}")
    logger.info(
        "PM: evaluating %d images from %d unique subjects",
        len(source),
        source["pmcardio_ecg_id"].nunique(),
    )
    native_scores = predict_paths(model, paths, batch_size, workers, amp, logger)
    y_true = source[SUBCLASS_COLUMNS].fillna(0).to_numpy(dtype=np.int64)
    projected_scores = project_subclass_scores(native_scores)

    keep_columns = [
        column
        for column in [
            "row_id",
            "image_file_path",
            "ptb_ecg_id",
            "pmcardio_ecg_id",
            "image_name",
            "image_relative_path",
            "image_id",
            "image_page",
            "ecg_number_of_pages",
            "ecg_format",
            "has_diagnostic_label",
        ]
        if column in source.columns
    ]
    image_frame = source[keep_columns].copy()
    add_native_columns(image_frame, native_scores, model.threshold)
    append_subclass_columns(image_frame, y_true, projected_scores, model.threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    image_frame.to_csv(output_dir / "image_predictions.csv", index=False)
    per_class_image, summary_image = multilabel_metrics(
        y_true, projected_scores, SUBCLASS_CLASSES, model.threshold
    )
    per_class_image.to_csv(output_dir / "image_level_per_class_metrics.csv", index=False)

    subject_frame, y_subject, scores_subject = aggregate_pm_subjects(
        source, y_true, projected_scores, native_scores, model.threshold
    )
    subject_frame.to_csv(output_dir / "subject_predictions.csv", index=False)
    per_class_subject, summary_subject = multilabel_metrics(
        y_subject, scores_subject, SUBCLASS_CLASSES, model.threshold
    )
    per_class_subject.to_csv(output_dir / "subject_level_per_class_metrics.csv", index=False)

    mapping = pd.DataFrame(
        {
            "class_index": range(len(SUBCLASS_CLASSES)),
            "subclass": SUBCLASS_CLASSES,
            "source_csv_column": SUBCLASS_COLUMNS,
            "native_score_source": [
                "max(" + ", ".join(NATIVE_CLASSES[index] for index in indices) + ")"
                if len(indices) > 1
                else NATIVE_CLASSES[indices[0]]
                for indices in SUBCLASS_NATIVE_INDICES
            ],
        }
    )
    mapping.to_csv(output_dir / "subclass_order_and_projection.csv", index=False)
    payload = {
        "image_level": summary_image,
        "subject_level": summary_subject,
        "n_images": int(len(source)),
        "n_subjects": int(source["pmcardio_ecg_id"].nunique()),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, ensure_ascii=False, indent=2)
    logger.info(
        "PM image level macro AUROC=%.6f macro AUPRC=%.6f macro F1=%.6f",
        summary_image["macro_auroc"],
        summary_image["macro_auprc"],
        summary_image["macro_f1"],
    )
    logger.info(
        "PM subject level macro AUROC=%.6f macro AUPRC=%.6f macro F1=%.6f",
        summary_subject["macro_auroc"],
        summary_subject["macro_auprc"],
        summary_subject["macro_f1"],
    )
    return {
        "image_level": summary_image,
        "subject_level": summary_subject,
        "image_per_class": per_class_image.to_dict(orient="records"),
        "subject_per_class": per_class_subject.to_dict(orient="records"),
        "n_images": int(len(source)),
        "n_subjects": int(source["pmcardio_ecg_id"].nunique()),
    }


def fmt(value) -> str:
    if value is None:
        return "NA"
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "NA" if not math.isfinite(value_float) else f"{value_float:.6f}"


def metric_table(metrics: Dict, keys: Sequence[str]) -> str:
    lines = ["| Metric | Value |", "|---|---:|"]
    for key in keys:
        lines.append(f"| {key} | {fmt(metrics.get(key))} |")
    return "\n".join(lines)


def per_class_markdown(rows: Sequence[Dict]) -> str:
    columns = ["class_index", "class", "positives", "auroc", "auprc", "f1", "sensitivity", "specificity"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column)
            values.append(str(value) if column in {"class", "class_index", "positives"} else fmt(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_results_markdown(
    output_root: Path,
    model_name: str,
    model,
    repo_root: Path,
    log_path: Path,
    chaoyang: Dict | None,
    pm: Dict | None,
) -> Path:
    title = "CeZIS ConvNeXt-Tiny" if model_name == "cezis" else "DSAIL-Nyeri EfficientNet-B5"
    lines = [
        f"# {title}: external image-only validation",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Reproducibility",
        "",
        f"- Repository: `{repo_root}`",
        f"- Native output order: `{NATIVE_CLASSES}`",
        f"- PM multilabel decision threshold: `{model.threshold}` (Chaoyang AUROC is threshold-free)",
        f"- Image preprocessing: {model.preprocessing}",
        f"- Log: `{log_path}`",
        "",
        "## Important label-scope note",
        "",
        "The public checkpoint has an 11-output PhysioNet Challenge 2024 head, not a genuine 23-output PTB-XL subclass head. "
        "For PM, the 23 labels are reported in the exact order used by `ours/src/code_v5_eval.py`. "
        "Scores are transparently projected from the appropriate native parent output: all CD subclasses use `CD`, all HYP subclasses use `HYP`, "
        "all STTC subclasses use `STTC`, the four MI subclasses use `max(Acute MI, Old MI)`, and NORM uses `NORM`. "
        "Consequently, subclasses within one parent share scores; these results measure parent-score transfer to each subclass and must not be described as a native 23-class model.",
        "",
        "## Checkpoint scope",
        "",
        model.checkpoint_scope,
        "",
    ]
    if chaoyang is not None:
        metrics = chaoyang["metrics"]
        lines.extend(
            [
                "## Chaoyang AF versus NAF",
                "",
                f"Evaluated {metrics['n']} images ({metrics['positives']} AF, {metrics['negatives']} NAF) using the continuous native `AFIB/AFL` score. No decision threshold is used.",
                "",
                metric_table(metrics, ["auroc"]),
                "",
                "Files: `chaoyang/image_predictions.csv`, `chaoyang/subgroup_summary.csv`, `chaoyang/metrics.json`.",
                "",
            ]
        )
    if pm is not None:
        image = pm["image_level"]
        subject = pm["subject_level"]
        summary_keys = [
            "macro_auroc",
            "macro_auprc",
            "macro_f1",
            "micro_auroc",
            "micro_auprc",
            "micro_f1",
            "f1_samples",
            "jaccard_samples",
            "hamming_loss",
            "exact_match_accuracy",
        ]
        lines.extend(
            [
                "## PM 23-subclass external validation",
                "",
                f"Evaluated every listed image: {pm['n_images']} images from {pm['n_subjects']} subjects/ECGs. "
                "Image-level results retain all repeated images; subject-level results average scores across all images belonging to one `pmcardio_ecg_id`.",
                "",
                "### Image level",
                "",
                metric_table(image, summary_keys),
                "",
                per_class_markdown(pm["image_per_class"]),
                "",
                "### Subject level (mean score across all images)",
                "",
                metric_table(subject, summary_keys),
                "",
                per_class_markdown(pm["subject_per_class"]),
                "",
                "Files: `PM/image_predictions.csv`, `PM/subject_predictions.csv`, "
                "`PM/image_level_per_class_metrics.csv`, `PM/subject_level_per_class_metrics.csv`, "
                "`PM/subclass_order_and_projection.csv`, `PM/metrics.json`.",
                "",
            ]
        )
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def infer_model_name(repo_root: Path) -> str:
    name = repo_root.name.lower()
    if "cezis" in name:
        return "cezis"
    if "dsail" in name or "nyeri" in name:
        return "dsail"
    raise ValueError("Cannot infer model type from repository name; pass --model")


def parse_args() -> argparse.Namespace:
    script_path = Path(__file__).resolve()
    default_repo = _ARCHIVE / "other-baseline/image" / script_path.parent.parent.name
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cezis", "dsail"], default=None)
    parser.add_argument("--repo-root", type=Path, default=default_repo)
    parser.add_argument("--dataset", choices=["all", "chaoyang", "pm"], default="all")
    parser.add_argument("--chaoyang-root", type=Path, default=DEFAULT_CHAOYANG)
    parser.add_argument("--pm-csv", type=Path, default=DEFAULT_PM_CSV)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--dependency-path", type=Path, default=DEFAULT_DEPS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--amp", action="store_true", help="Use CUDA float16 autocast")
    parser.add_argument("--max-images", type=int, default=None, help="Smoke-test limit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    model_name = args.model or infer_model_name(repo_root)
    output_root = (args.output_root or (_OUTPUT / "image" / model_name / "result")).resolve()
    log_dir = (args.log_dir or (_OUTPUT / "image" / model_name / "log")).resolve()
    logger, log_path = setup_logging(log_dir, model_name)
    set_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    logger.info("Model=%s repo=%s device=%s", model_name, repo_root, device)
    if device.type == "cuda":
        logger.info("GPU=%s", torch.cuda.get_device_name(device))

    if model_name == "cezis":
        model = CeZISModel(repo_root, device, logger)
        batch_size = args.batch_size or 16
    else:
        model = DSAILModel(repo_root, device, logger, args.dependency_path)
        batch_size = args.batch_size or 32

    chaoyang_results = None
    pm_results = None
    if args.dataset in {"all", "chaoyang"}:
        chaoyang_results = evaluate_chaoyang(
            model,
            args.chaoyang_root,
            output_root / "chaoyang",
            batch_size,
            args.workers,
            args.amp,
            args.max_images,
            logger,
        )
    if args.dataset in {"all", "pm"}:
        pm_results = evaluate_pm(
            model,
            args.pm_csv,
            output_root / "PM",
            batch_size,
            args.workers,
            args.amp,
            args.max_images,
            logger,
        )

    result_path = write_results_markdown(
        output_root,
        model_name,
        model,
        repo_root,
        log_path,
        chaoyang_results,
        pm_results,
    )
    logger.info("Finished. Results markdown: %s", result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
