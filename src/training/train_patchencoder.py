#!/usr/bin/env python3
"""Train one v2 PatchECG encoder variant on one paired PTB-XL fold."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchecg_paths as paths

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import time
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset


ROOT_DIR = paths.OUTPUT / "training"
OURS_REFERENCE_SRC = paths.MODELS
FOUNDER_REFERENCE_SRC = paths.MODELS / "ecgfounder/PatchEncoder/src"
FOUNDER_PRETRAINED = paths.FOUNDER / "1_lead_ECGFounder.pth"

LABELS = (
    "NORM", "LAFB/LPFB", "IRBBB", "ILBBB", "CLBBB", "CRBBB",
    "_AVB", "IVCD", "WPW", "LVH", "RVH", "LAO/LAE", "RAO/RAE",
    "SEHYP", "AMI", "IMI", "LMI", "PMI", "ISCA", "ISCI", "ISC_",
    "STTC", "NST_",
)
FOLD_PAIRS: Dict[int, Tuple[int, int]] = {
    1: (2, 1),
    2: (4, 3),
    3: (6, 5),
    4: (8, 7),
    5: (10, 9),
}
# Counts reproduced from the original five training logs after removing ECGs
# without a diagnostic subclass label: train, validation, test.
EXPECTED_SPLIT_COUNTS = {
    1: (17111, 2139, 2138),
    2: (17108, 2150, 2130),
    3: (17124, 2135, 2129),
    4: (17125, 2134, 2129),
    5: (17084, 2146, 2158),
}
PATCH_LENGTH = 64
NUMBER_OF_PATCHES = 15
EMBED_DIM = 768


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", required=True, choices=("projection", "net1d", "ecgfounder")
    )
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:0"
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Limit batches per epoch for debugging; 0 uses all batches.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one training and one validation batch without saving a checkpoint.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested!r} requested, but CUDA is unavailable.")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_reference_paths() -> None:
    reference = str(OURS_REFERENCE_SRC.resolve())
    if reference not in sys.path:
        sys.path.insert(0, reference)


def normalize_and_patch(signal: np.ndarray) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    if signal.shape != (12, 1000):
        raise ValueError(f"Expected a [12, 1000] ECG, got {signal.shape}")
    finite = np.isfinite(signal)
    if not finite.any():
        raise ValueError("ECG contains no finite values after masking.")
    mean = float(np.nanmean(signal))
    std = float(np.nanstd(signal))
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid ECG normalization values: mean={mean}, std={std}")
    signal = (signal - mean) / std
    patches = signal[:, : NUMBER_OF_PATCHES * PATCH_LENGTH].reshape(
        12, NUMBER_OF_PATCHES, PATCH_LENGTH
    )
    return np.ascontiguousarray(patches, dtype=np.float32)


class TrainingPatchDataset(Dataset):
    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        indices: Sequence[int],
        add_mask,
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.add_mask = add_mask

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        source_index = int(self.indices[index])
        signal = np.array(self.signals[source_index], dtype=np.float32, copy=True).T
        signal = self.add_mask(signal)
        patches = normalize_and_patch(signal)
        label = np.array(self.labels[source_index], dtype=np.float32, copy=True)
        return torch.from_numpy(patches), torch.from_numpy(label)


class FixedLayoutPatchDataset(Dataset):
    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        indices: Sequence[int],
        layouts: Sequence[int],
        generate_layout,
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.layouts = np.asarray(layouts, dtype=np.int64)
        self.generate_layout = generate_layout
        if len(self.indices) != len(self.layouts):
            raise ValueError("Each validation/test sample must have one fixed layout.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        source_index = int(self.indices[index])
        row_major_signal = np.array(
            self.signals[source_index], dtype=np.float32, copy=True
        )
        layout_signal = self.generate_layout(
            row_major_signal, length=1000, layout=int(self.layouts[index])
        )
        patches = normalize_and_patch(np.asarray(layout_signal).T)
        label = np.array(self.labels[source_index], dtype=np.float32, copy=True)
        return torch.from_numpy(patches), torch.from_numpy(label)


def load_founder_net1d_class():
    module_path = FOUNDER_REFERENCE_SRC / "net1d.py"
    spec = importlib.util.spec_from_file_location("patch_ecg_v2_founder_net1d", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load ECGFounder Net1D from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Net1D


def build_models(method: str, device: torch.device):
    add_reference_paths()
    from my_transformer import VisionTransformer_2dembedding_v2  # pylint: disable=import-error,import-outside-toplevel

    if method == "projection":
        from code_v5_projection import Projection1  # pylint: disable=import-error,import-outside-toplevel

        encoder = Projection1(
            input_dim=PATCH_LENGTH,
            output_dim=EMBED_DIM,
            bias=0.1,
        )
        learning_rate = 1e-4
        weight_decay = 1e-5
    elif method == "net1d":
        from code_v5_eval import Net1D  # pylint: disable=import-error,import-outside-toplevel

        encoder = Net1D(
            in_channels=2,
            base_filters=16,
            ratio=1.0,
            filter_list=[16, 32, 32, 40, 40, 64, 64],
            m_blocks_list=[2, 2, 2, 2, 2, 2, 2],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            n_classes=EMBED_DIM,
        )
        learning_rate = 1e-3
        weight_decay = 1e-4
    elif method == "ecgfounder":
        FounderNet1D = load_founder_net1d_class()
        encoder = FounderNet1D(
            in_channels=1,
            base_filters=64,
            ratio=1.0,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            verbose=False,
            use_bn=False,
            use_do=False,
            n_classes=EMBED_DIM,
        )
        if not FOUNDER_PRETRAINED.is_file():
            raise FileNotFoundError(f"ECGFounder pretrained checkpoint missing: {FOUNDER_PRETRAINED}")
        pretrained = torch.load(FOUNDER_PRETRAINED, map_location="cpu")
        if "state_dict" not in pretrained:
            raise KeyError("ECGFounder pretrained checkpoint lacks 'state_dict'.")
        backbone = {
            key: value
            for key, value in pretrained["state_dict"].items()
            if not key.startswith("dense.")
        }
        incompatible = encoder.load_state_dict(backbone, strict=False)
        if set(incompatible.missing_keys) != {"dense.weight", "dense.bias"}:
            raise RuntimeError(
                f"Unexpected ECGFounder missing keys: {incompatible.missing_keys}"
            )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected ECGFounder keys: {incompatible.unexpected_keys}"
            )
        # Match code_v5.py: replace and train only the dense adaptation layer.
        encoder.dense = nn.Linear(encoder.dense.in_features, EMBED_DIM)
        for name, parameter in encoder.named_parameters():
            parameter.requires_grad = "dense" in name
        learning_rate = 1e-4
        weight_decay = 1e-4
    else:
        raise ValueError(f"Unsupported method: {method!r}")

    classifier = VisionTransformer_2dembedding_v2(
        embed_dim=EMBED_DIM,
        depth=3,
        num_heads=8,
        representation_size=None,
        num_classes=len(LABELS),
        num_patch=NUMBER_OF_PATCHES,
        channel=12,
        drop_ratio=0.0,
        attn_drop_ratio=0.0,
        drop_path_ratio=0.0,
    )
    encoder.to(device)
    classifier.to(device)
    return encoder, classifier, learning_rate, weight_decay


def forward_logits(
    patches: torch.Tensor,
    encoder: nn.Module,
    classifier: nn.Module,
    method: str,
    training_mask: bool,
) -> torch.Tensor:
    missing_values = torch.isnan(patches)
    if training_mask:
        missing_patches = missing_values.any(dim=-1)
    else:
        # Reference validation/test code keeps partially observed boundary patches.
        missing_patches = missing_values.all(dim=-1)
    mask_channel = (~missing_values).to(dtype=patches.dtype)
    signal_channel = torch.nan_to_num(patches, nan=0.0)
    batch, channels, number_of_patches, patch_length = signal_channel.shape

    if method == "projection":
        encoded = encoder(signal_channel)
    elif method == "net1d":
        flat_signal = signal_channel.reshape(-1, patch_length)
        flat_mask = mask_channel.reshape(-1, patch_length)
        encoder_input = torch.stack((flat_signal, flat_mask), dim=1)
        encoded = encoder(encoder_input).reshape(
            batch, channels, number_of_patches, EMBED_DIM
        )
    elif method == "ecgfounder":
        flat_signal = signal_channel.reshape(-1, patch_length)
        encoded = encoder(flat_signal.unsqueeze(1)).reshape(
            batch, channels, number_of_patches, EMBED_DIM
        )
    else:
        raise ValueError(f"Unsupported method: {method!r}")

    encoded = encoded.masked_fill(missing_patches.unsqueeze(-1), 0.0)
    return classifier(encoded)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    drop_last: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def evaluate(
    loader: DataLoader,
    encoder: nn.Module,
    classifier: nn.Module,
    method: str,
    device: torch.device,
    max_batches: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    classifier.eval()
    all_labels: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    with torch.inference_mode():
        for batch_index, (patches, labels) in enumerate(loader):
            patches = patches.to(device, non_blocking=True)
            logits = forward_logits(
                patches, encoder, classifier, method, training_mask=False
            )
            all_labels.append(labels.numpy())
            all_scores.append(torch.sigmoid(logits).cpu().numpy())
            if max_batches and batch_index + 1 >= max_batches:
                break
    return np.concatenate(all_labels), np.concatenate(all_scores)


def per_class_auroc(labels: np.ndarray, scores: np.ndarray) -> List[float]:
    results: List[float] = []
    for index in range(labels.shape[1]):
        unique = np.unique(labels[:, index])
        if len(unique) != 2:
            results.append(float("nan"))
        else:
            results.append(float(roc_auc_score(labels[:, index], scores[:, index])))
    return results


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch-size must be positive.")
    if args.num_workers < 0 or args.max_train_batches < 0:
        raise ValueError("Worker and batch limits cannot be negative.")

    fold_seed = args.seed + args.fold
    seed_everything(fold_seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    checkpoint_dir = args.output_root / args.method / "model" / f"{args.fold}fold"
    checkpoint_path = checkpoint_dir / f"checkpoint_{args.epochs}.pth"
    if checkpoint_path.exists() and not args.overwrite and not args.smoke_test:
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}. Use --overwrite to replace it."
        )

    cache_paths = {
        "signals": args.cache_dir / "signals.npy",
        "labels": args.cache_dir / "labels.npy",
        "strat_folds": args.cache_dir / "strat_folds.npy",
    }
    missing_cache = [str(path) for path in cache_paths.values() if not path.is_file()]
    if missing_cache:
        raise FileNotFoundError(f"PTB-XL cache files are missing: {missing_cache}")
    signals = np.load(cache_paths["signals"], mmap_mode="r", allow_pickle=False)
    labels = np.load(cache_paths["labels"], mmap_mode="r", allow_pickle=False)
    strat_folds = np.load(
        cache_paths["strat_folds"], mmap_mode="r", allow_pickle=False
    )
    if signals.shape[0] != labels.shape[0] or signals.shape[0] != len(strat_folds):
        raise ValueError("PTB-XL cache arrays have inconsistent sample counts.")

    test_fold, validation_fold = FOLD_PAIRS[args.fold]
    has_label = labels.sum(axis=1) > 0
    train_indices = np.flatnonzero(
        has_label
        & (strat_folds != test_fold)
        & (strat_folds != validation_fold)
    )
    validation_indices = np.flatnonzero(has_label & (strat_folds == validation_fold))
    test_indices = np.flatnonzero(has_label & (strat_folds == test_fold))
    split_counts = (
        len(train_indices),
        len(validation_indices),
        len(test_indices),
    )
    if split_counts != EXPECTED_SPLIT_COUNTS[args.fold]:
        raise ValueError(
            f"Fold {args.fold} split counts {split_counts} do not match "
            f"reference counts {EXPECTED_SPLIT_COUNTS[args.fold]}."
        )

    add_reference_paths()
    from new_utils import add_mask, gen_true_ecg_layout  # pylint: disable=import-error,import-outside-toplevel
    from utils import MultiLabelFocalLoss, find_optimal_thresholds  # pylint: disable=import-error,import-outside-toplevel

    layout_rng = np.random.RandomState(fold_seed)
    validation_layouts = layout_rng.choice(
        np.arange(6), size=len(validation_indices), replace=True
    )
    test_layouts = layout_rng.choice(np.arange(6), size=len(test_indices), replace=True)

    train_dataset = TrainingPatchDataset(
        signals, labels, train_indices, add_mask=add_mask
    )
    validation_dataset = FixedLayoutPatchDataset(
        signals,
        labels,
        validation_indices,
        validation_layouts,
        generate_layout=gen_true_ecg_layout,
    )
    test_dataset = FixedLayoutPatchDataset(
        signals,
        labels,
        test_indices,
        test_layouts,
        generate_layout=gen_true_ecg_layout,
    )
    train_loader = make_loader(
        train_dataset, args.batch_size, args.num_workers, device, drop_last=True
    )
    validation_loader = make_loader(
        validation_dataset, args.batch_size, args.num_workers, device, drop_last=False
    )
    test_loader = make_loader(
        test_dataset, args.batch_size, args.num_workers, device, drop_last=False
    )

    # Reset the training-mask RNG after fixed validation/test layouts are selected.
    np.random.seed(fold_seed)
    encoder, classifier, learning_rate, weight_decay = build_models(args.method, device)
    trainable_parameters: Iterable[nn.Parameter] = (
        parameter
        for parameter in list(encoder.parameters()) + list(classifier.parameters())
        if parameter.requires_grad
    )
    optimizer = torch.optim.Adam(
        trainable_parameters, lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=10
    )
    loss_function = MultiLabelFocalLoss()

    configuration = {
        "method": args.method,
        "fold": args.fold,
        "test_strat_fold": test_fold,
        "validation_strat_fold": validation_fold,
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "epochs": 1 if args.smoke_test else args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "seed": fold_seed,
        "device": str(device),
    }
    print(json.dumps(configuration, indent=2), flush=True)

    epochs_to_run = 1 if args.smoke_test else args.epochs
    max_train_batches = 1 if args.smoke_test else args.max_train_batches
    total_start = time.time()
    for epoch_index in range(epochs_to_run):
        encoder.train()
        classifier.train()
        losses: List[float] = []
        epoch_start = time.time()
        for batch_index, (patches, batch_labels) in enumerate(train_loader):
            patches = patches.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            logits = forward_logits(
                patches, encoder, classifier, args.method, training_mask=True
            )
            loss = loss_function(logits.float(), batch_labels.float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if max_train_batches and batch_index + 1 >= max_train_batches:
                break
        if not losses:
            raise RuntimeError("Training loader produced no batches.")
        # Compatibility with the supplied reference scripts, which step this
        # scheduler with the zero-based epoch index rather than a loss value.
        scheduler.step(float(epoch_index))
        current_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.time() - epoch_start
        print(
            f"epoch={epoch_index + 1:02d}/{epochs_to_run:02d} "
            f"loss={np.mean(losses):.8f} lr={current_lr:.8g} "
            f"batches={len(losses)} seconds={elapsed:.2f}",
            flush=True,
        )

    if args.smoke_test:
        smoke_labels, smoke_scores = evaluate(
            validation_loader,
            encoder,
            classifier,
            args.method,
            device,
            max_batches=1,
        )
        print(
            f"SMOKE_TEST_OK labels={smoke_labels.shape} scores={smoke_scores.shape}",
            flush=True,
        )
        return

    validation_labels, validation_scores = evaluate(
        validation_loader, encoder, classifier, args.method, device
    )
    test_labels, test_scores = evaluate(
        test_loader, encoder, classifier, args.method, device
    )
    validation_aurocs = per_class_auroc(validation_labels, validation_scores)
    test_aurocs = per_class_auroc(test_labels, test_scores)
    validation_macro = float(np.nanmean(validation_aurocs))
    test_macro = float(np.nanmean(test_aurocs))
    thresholds = find_optimal_thresholds(validation_labels, validation_scores)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    temporary_checkpoint = checkpoint_dir / f"checkpoint_{args.epochs}.tmp.pth"
    checkpoint = {
        "model1": encoder.state_dict(),
        "model2": classifier.state_dict(),
        "Avg_AUC_Test": test_macro,
        "Best_thresholds": thresholds,
        "method": args.method,
        "fold": args.fold,
        "epoch": args.epochs,
        "seed": fold_seed,
        "test_strat_fold": test_fold,
        "validation_strat_fold": validation_fold,
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
        "validation_macro_auroc_23classes": validation_macro,
        "test_macro_auroc_23classes": test_macro,
        "validation_aurocs_23classes": validation_aurocs,
        "test_aurocs_23classes": test_aurocs,
        "training_config": configuration,
    }
    try:
        torch.save(checkpoint, temporary_checkpoint)
        os.replace(temporary_checkpoint, checkpoint_path)
    finally:
        temporary_checkpoint.unlink(missing_ok=True)

    total_elapsed = time.time() - total_start
    print(f"validation_macro_auroc_23classes={validation_macro:.6f}", flush=True)
    print(f"test_macro_auroc_23classes={test_macro:.6f}", flush=True)
    print(f"checkpoint={checkpoint_path}", flush=True)
    print(f"training_seconds={total_elapsed:.2f}", flush=True)

    del checkpoint, validation_scores, test_scores, encoder, classifier
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
