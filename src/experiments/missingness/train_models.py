#!/usr/bin/env python3
"""Rebuild the three five-fold baselines without reusable checkpoints."""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset, TensorDataset

from exp_common import (
    CODE_TEMP,
    MEDFORMER_ROOT,
    SIMMTM_ROOT,
    TIMEXER_ROOT,
    add_sys_path,
    assert_allowed_write,
    checkpoint_path,
    ensure_allowed_directories,
    iter_batches,
    load_cache,
    set_seed,
    split_indices,
)


class MultiLabelFocalLoss(torch.nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probability_correct = torch.exp(-bce)
        return (
            self.alpha * (1.0 - probability_correct).pow(self.gamma) * bce
        ).mean()


class IndexedCacheDataset(Dataset):
    def __init__(
        self, signals: np.ndarray, labels: np.ndarray, indices: Sequence[int]
    ) -> None:
        self.signals = signals
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        source = int(self.indices[position])
        signal = np.array(self.signals[source], dtype=np.float32, copy=True)
        label = np.array(self.labels[source], dtype=np.float32, copy=True)
        return torch.from_numpy(signal), torch.from_numpy(label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("medformer", "timexer", "simmtm")
    )
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def state_to_cpu(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}


def atomic_torch_save(path: Path, payload: Dict[str, object]) -> None:
    path = assert_allowed_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def build_loader(
    signals: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    seed: int,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        IndexedCacheDataset(signals, labels, indices),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def medformer_model() -> torch.nn.Module:
    add_sys_path(MEDFORMER_ROOT)
    from models.Medformer import Model

    config = SimpleNamespace(
        task_name="my_classification",
        seq_len=1000,
        pred_len=0,
        enc_in=12,
        num_class=23,
        output_attention=False,
        single_channel=False,
        patch_len_list="2,4,8,8,16,16,16,16,32,32,32,32,32,32,32,32",
        augmentations=(
            "flip0.5,shuffle0.5,frequency0.1,jitter0.2,scale0.2,mask0.1,drop0.5"
        ),
        d_model=128,
        n_heads=8,
        e_layers=6,
        d_layers=1,
        d_ff=256,
        factor=1,
        dropout=0.1,
        activation="gelu",
        no_inter_attn=False,
    )
    return Model(config).float()


def timexer_model() -> torch.nn.Module:
    add_sys_path(TIMEXER_ROOT)
    from models.TimeXer import Model

    config = SimpleNamespace(
        task_name="my_classificaion",
        features="M",
        seq_len=1000,
        pred_len=0,
        enc_in=12,
        num_class=23,
        use_norm=1,
        patch_len=16,
        d_model=512,
        n_heads=8,
        e_layers=1,
        d_layers=1,
        d_ff=2048,
        factor=3,
        dropout=0.1,
        embed="timeF",
        freq="h",
        activation="gelu",
        output_attention=False,
    )
    return Model(config).float()


def time_mark(device: torch.device) -> torch.Tensor:
    axis = -0.5 + np.arange(1000, dtype=np.float32) / 999.0
    return torch.from_numpy(np.tile(axis[:, None], (1, 4))).to(device)


def train_medformer_or_timexer(
    model_name: str,
    fold: int,
    signals: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    device: torch.device,
    num_workers: int,
    smoke_test: bool,
) -> Tuple[torch.nn.Module, Dict[str, object]]:
    if model_name == "medformer":
        seed, epochs, batch_size, learning_rate = 41, 30, 16, 1e-4
        model = medformer_model().to(device)
    else:
        seed, epochs, batch_size, learning_rate = 40, 10, 16, 1e-4
        model = timexer_model().to(device)
    if smoke_test:
        train_indices = train_indices[:32]
        epochs = 1
    loader = build_loader(
        signals,
        labels,
        train_indices,
        batch_size,
        seed + fold,
        device,
        num_workers,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = MultiLabelFocalLoss()
    base_mark = time_mark(device) if model_name == "timexer" else None
    for epoch in range(1, epochs + 1):
        started = time.time()
        losses: List[float] = []
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            if model_name == "medformer":
                padding_mask = torch.ones(
                    (len(batch_x), 1000), dtype=torch.float32, device=device
                )
                logits = model(batch_x, padding_mask, None, None)
            else:
                marks = base_mark.unsqueeze(0).expand(len(batch_x), -1, -1)
                logits = model(batch_x, marks, None, None)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if model_name == "timexer" and epoch % 5 == 0:
            new_rate = learning_rate * (0.5 ** (epoch - 1))
            for group in optimizer.param_groups:
                group["lr"] = new_rate
        print(
            f"{model_name} fold={fold} epoch={epoch}/{epochs} "
            f"loss={np.mean(losses):.7f} seconds={time.time() - started:.1f}",
            flush=True,
        )
    metadata = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "training_records": int(len(train_indices)),
        "protocol_source": str(
            (MEDFORMER_ROOT if model_name == "medformer" else TIMEXER_ROOT)
            / "eva_PM/code/train_evaluate_pmcardio.py"
        ),
    }
    return model, metadata


def build_simmtm_inputs(
    signals: np.ndarray, indices: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    output = np.empty((len(indices), 1, 178), dtype=np.float32)
    for start, stop in iter_batches(len(indices), batch_size):
        values = np.asarray(signals[indices[start:stop]], dtype=np.float32)
        means = values.mean(axis=(1, 2), keepdims=True)
        stds = values.std(axis=(1, 2), keepdims=True)
        if np.any(stds <= 1e-8):
            raise ValueError("Constant ECG encountered while preparing SimMTM")
        normalized = (values - means) / stds
        output[start:stop, 0, :] = normalized[:, :178, 0]
    return output


def import_simmtm():
    add_sys_path(SIMMTM_ROOT / "code")
    add_sys_path(SIMMTM_ROOT)
    from model import TFC, target_classifier
    from config_files.SleepEEG_Configs import Config
    from utils.augmentations import data_transform_masked4cl

    return TFC, target_classifier, Config, data_transform_masked4cl


def simmtm_arguments() -> SimpleNamespace:
    return SimpleNamespace(
        training_mode="pre_train",
        masking_ratio=0.5,
        positive_nums=3,
        lm=3,
        temperature=0.2,
        pretrain_epoch=10,
        finetune_epoch=300,
    )


def train_simmtm(
    fold: int,
    signals: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    device: torch.device,
    num_workers: int,
    smoke_test: bool,
):
    seed = 40
    TFC, TargetClassifier, Config, transform_masked = import_simmtm()
    configs = Config()
    args = simmtm_arguments()
    pretrain_epochs = 1 if smoke_test else 10
    finetune_epochs = 1 if smoke_test else 300
    if smoke_test:
        train_indices = train_indices[:64]
        validation_indices = validation_indices[:64]
    train_input = build_simmtm_inputs(signals, train_indices)
    validation_input = build_simmtm_inputs(signals, validation_indices)
    train_labels = np.asarray(labels[train_indices], dtype=np.float32)
    validation_labels = np.asarray(labels[validation_indices], dtype=np.float32)

    model = TFC(configs, args).to(device)
    pretrain_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_input), torch.from_numpy(train_labels)),
        batch_size=32,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
        betas=(configs.beta1, configs.beta2),
        weight_decay=0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=pretrain_epochs
    )
    for epoch in range(1, pretrain_epochs + 1):
        started = time.time()
        losses: List[float] = []
        contrastive_losses: List[float] = []
        reconstruction_losses: List[float] = []
        model.train()
        for data, _ in pretrain_loader:
            optimizer.zero_grad(set_to_none=True)
            masked, _ = transform_masked(data, 0.5, 3, 3)
            combined = torch.cat((data, masked), dim=0).float().to(
                device, non_blocking=True
            )
            loss, contrastive, reconstruction = model(combined, pretrain=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            contrastive_losses.append(float(contrastive.detach().cpu()))
            reconstruction_losses.append(float(reconstruction.detach().cpu()))
        scheduler.step()
        print(
            f"simmtm fold={fold} pretrain={epoch}/{pretrain_epochs} "
            f"loss={np.mean(losses):.7f} cl={np.mean(contrastive_losses):.7f} "
            f"rb={np.mean(reconstruction_losses):.7f} "
            f"seconds={time.time() - started:.1f}",
            flush=True,
        )

    finetune_model = TFC(configs, args).to(device)
    finetune_model.load_state_dict(model.state_dict(), strict=True)
    del model
    model = finetune_model
    classifier = TargetClassifier(configs).to(device)
    finetune_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(validation_input), torch.from_numpy(validation_labels)
        ),
        batch_size=32,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model_optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
        betas=(configs.beta1, configs.beta2),
        weight_decay=0,
    )
    classifier_optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=1e-4,
        betas=(configs.beta1, configs.beta2),
        weight_decay=0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        model_optimizer, T_max=finetune_epochs
    )
    criterion = MultiLabelFocalLoss()
    for epoch in range(1, finetune_epochs + 1):
        started = time.time()
        losses = []
        model.train()
        classifier.train()
        for data, target in finetune_loader:
            data = data.float().to(device, non_blocking=True)
            target = target.float().to(device, non_blocking=True)
            model_optimizer.zero_grad(set_to_none=True)
            classifier_optimizer.zero_grad(set_to_none=True)
            features, _ = model(data)
            logits = classifier(features)
            loss = criterion(logits, target)
            loss.backward()
            model_optimizer.step()
            classifier_optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scheduler.step(mean_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == finetune_epochs:
            print(
                f"simmtm fold={fold} finetune={epoch}/{finetune_epochs} "
                f"loss={mean_loss:.7f} seconds={time.time() - started:.1f}",
                flush=True,
            )
    metadata = {
        "seed": seed,
        "pretrain_epochs": pretrain_epochs,
        "finetune_epochs": finetune_epochs,
        "batch_size": 32,
        "pretrain_learning_rate": 1e-4,
        "learning_rate": 1e-4,
        "masking_ratio": 0.5,
        "positive_nums": 3,
        "lm": 3,
        "temperature": 0.2,
        "pretraining_records": int(len(train_indices)),
        "supervised_validation_records": int(len(validation_indices)),
        "protocol_source": str(
            SIMMTM_ROOT / "eva_PM/code/train_evaluate_pmcardio.py"
        ),
    }
    return model, classifier, metadata


def main() -> None:
    args = parse_args()
    ensure_allowed_directories()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for {args.device}")
    effective_seed = (41 if args.model == "medformer" else 40)
    set_seed(effective_seed, deterministic=args.model != "simmtm")
    arrays = load_cache("r")
    split = split_indices(arrays["labels"], arrays["folds"], args.fold)
    output = checkpoint_path(args.model, args.fold)
    if output.is_file() and not args.smoke_test:
        existing = torch.load(output, map_location="cpu")
        if existing.get("complete") is True:
            print(f"SKIP complete checkpoint: {output}", flush=True)
            return

    print(
        f"START model={args.model} fold={args.fold} device={device} "
        f"train={len(split['train'])} validation={len(split['validation'])}",
        flush=True,
    )
    started = time.time()
    if args.model in ("medformer", "timexer"):
        model, metadata = train_medformer_or_timexer(
            args.model,
            args.fold,
            arrays["signals"],
            arrays["labels"],
            split["train"],
            device,
            args.num_workers,
            args.smoke_test,
        )
        payload = {
            "complete": True,
            "model": args.model,
            "fold": args.fold,
            "state_dict": state_to_cpu(model),
            "training": metadata,
        }
    else:
        model, classifier, metadata = train_simmtm(
            args.fold,
            arrays["signals"],
            arrays["labels"],
            split["train"],
            split["validation"],
            device,
            args.num_workers,
            args.smoke_test,
        )
        payload = {
            "complete": True,
            "model": args.model,
            "fold": args.fold,
            "model_state": state_to_cpu(model),
            "classifier_state": state_to_cpu(classifier),
            "training": metadata,
        }
    if args.smoke_test:
        print(
            f"SMOKE PASS model={args.model} fold={args.fold} "
            f"seconds={time.time() - started:.1f}",
            flush=True,
        )
        return
    atomic_torch_save(output, payload)
    print(
        f"COMPLETE model={args.model} fold={args.fold} "
        f"checkpoint={output} seconds={time.time() - started:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
