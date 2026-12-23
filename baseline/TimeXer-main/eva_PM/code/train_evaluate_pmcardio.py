#!/usr/bin/env python3
"""Retrain one TimeXer PTB-XL fold in memory and evaluate PM-ECG-ID."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from pm_common import (
    _OUTPUT,
    DATA_CSV,
    PTBXL_ROOT,
    MultiLabelFocalLoss,
    load_ptbxl_fold,
    prepare_external_dataset,
    prepare_standard_external_input,
    resolve_device,
    save_auroc_outputs,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    code_dir = Path(__file__).resolve().parent
    project_root = code_dir.parent.parent
    parser = argparse.ArgumentParser(
        description="Train one TimeXer fold on PTB-XL, then evaluate PM-ECG-ID."
    )
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--output-root", type=Path, default=_OUTPUT / "TimeXer-main/eva_PM")
    parser.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    parser.add_argument("--data-csv", type=Path, default=DATA_CSV)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def build_model(project_root: Path) -> torch.nn.Module:
    root_text = str(project_root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from models.TimeXer import Model

    config = SimpleNamespace(
        task_name="my_classificaion",  # spelling used by this repository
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


def train_model(
    model: torch.nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = MultiLabelFocalLoss()
    base_mark = time_mark(device)
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        losses: List[float] = []
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            marks = base_mark.unsqueeze(0).expand(len(batch_x), -1, -1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, marks, None, None)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch % 5 == 0:
            # Exact type1 schedule invoked every fifth epoch in the source trainer.
            new_lr = args.learning_rate * (0.5 ** (epoch - 1))
            for group in optimizer.param_groups:
                group["lr"] = new_lr
            print(f"TimeXer fold {args.fold}: learning rate -> {new_lr:.9g}")
        print(
            f"TimeXer fold {args.fold} epoch {epoch}: "
            f"loss={np.mean(losses):.6f}, seconds={time.time() - started:.1f}"
        )


def predict(
    model: torch.nn.Module,
    signals: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    fold: int,
) -> np.ndarray:
    values = prepare_standard_external_input(signals)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(values)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    base_mark = time_mark(device)
    scores: List[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for (batch_x,) in tqdm(
            loader, desc=f"TimeXer fold {fold} PM evaluation", mininterval=30.0
        ):
            batch_x = batch_x.to(device, non_blocking=True).float()
            marks = base_mark.unsqueeze(0).expand(len(batch_x), -1, -1)
            scores.append(torch.sigmoid(model(batch_x, marks, None, None)).cpu().numpy())
    output = np.concatenate(scores).astype(np.float32, copy=False)
    if output.shape != (700, 23):
        raise ValueError(f"Unexpected TimeXer prediction shape: {output.shape}")
    return output


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("Epoch and batch-size arguments must be positive")
    if not args.project_root.is_dir():
        raise FileNotFoundError(f"TimeXer project root not found: {args.project_root}")
    device = resolve_device(args.device)
    set_seed(args.seed, deterministic=True)
    print(f"TimeXer fold {args.fold} using {device}")

    limit = 2 if args.smoke_test else None
    x_train, y_train, x_validation, y_validation = load_ptbxl_fold(
        args.ptbxl_root, args.fold, load_limit=limit
    )
    print(f"loaded validation data (not used for model selection): {x_validation.shape}")
    del x_validation, y_validation
    external_signals, external_labels = prepare_external_dataset(args.data_csv)
    model = build_model(args.project_root).to(device)

    if args.smoke_test:
        model.eval()
        marks = time_mark(device).unsqueeze(0).expand(len(x_train), -1, -1)
        with torch.inference_mode():
            train_logits = model(torch.from_numpy(x_train).to(device), marks, None, None)
            external_values = prepare_standard_external_input(external_signals[:2])
            external_logits = model(
                torch.from_numpy(external_values).to(device), marks, None, None
            )
        print(
            "TimeXer smoke test passed: "
            f"train_logits={tuple(train_logits.shape)}, "
            f"external_logits={tuple(external_logits.shape)}, labels={external_labels.shape}"
        )
        return

    train_model(model, x_train, y_train, device, args)
    del x_train, y_train
    scores = predict(
        model,
        external_signals,
        device,
        args.eval_batch_size,
        args.num_workers,
        args.fold,
    )
    save_auroc_outputs(
        external_labels, scores, args.fold, args.output_root, "TimeXer", args.dpi
    )


if __name__ == "__main__":
    main()
