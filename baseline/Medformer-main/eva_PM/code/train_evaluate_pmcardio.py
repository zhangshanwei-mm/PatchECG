#!/usr/bin/env python3
"""Retrain one Medformer PTB-XL fold in memory and evaluate PM-ECG-ID."""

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
        description="Train one Medformer fold on PTB-XL, then evaluate PM-ECG-ID."
    )
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--output-root", type=Path, default=_OUTPUT / "Medformer-main/eva_PM")
    parser.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    parser.add_argument("--data-csv", type=Path, default=DATA_CSV)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Load two PTB-XL records and PM data, run forward passes, write nothing.",
    )
    return parser.parse_args()


def build_model(project_root: Path) -> torch.nn.Module:
    root_text = str(project_root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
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
        augmentations="flip0.5,shuffle0.5,frequency0.1,jitter0.2,scale0.2,mask0.1,drop0.5",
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
    model.train()
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        losses: List[float] = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True).float()
            batch_y = batch_y.to(device, non_blocking=True).float()
            padding_mask = torch.ones(
                (len(batch_x), batch_x.shape[1]), device=device, dtype=torch.float32
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x, padding_mask, None, None)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"Medformer fold {args.fold} epoch {epoch}: "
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
    scores: List[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for (batch_x,) in tqdm(
            loader, desc=f"Medformer fold {fold} PM evaluation", mininterval=30.0
        ):
            batch_x = batch_x.to(device, non_blocking=True).float()
            padding_mask = torch.ones(
                (len(batch_x), batch_x.shape[1]), device=device, dtype=torch.float32
            )
            logits = model(batch_x, padding_mask, None, None)
            scores.append(torch.sigmoid(logits).cpu().numpy())
    output = np.concatenate(scores).astype(np.float32, copy=False)
    if output.shape != (700, 23):
        raise ValueError(f"Unexpected Medformer prediction shape: {output.shape}")
    return output


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.eval_batch_size <= 0:
        raise ValueError("Epoch and batch-size arguments must be positive")
    if not args.project_root.is_dir():
        raise FileNotFoundError(f"Medformer project root not found: {args.project_root}")
    device = resolve_device(args.device)
    set_seed(args.seed, deterministic=True)
    print(f"Medformer fold {args.fold} using {device}")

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
        with torch.inference_mode():
            train_batch = torch.from_numpy(x_train).to(device)
            mask = torch.ones((len(train_batch), 1000), device=device)
            train_logits = model(train_batch, mask, None, None)
            external_batch = torch.from_numpy(
                prepare_standard_external_input(external_signals[:2])
            ).to(device)
            external_logits = model(external_batch, mask, None, None)
        print(
            "Medformer smoke test passed: "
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
        external_labels, scores, args.fold, args.output_root, "Medformer", args.dpi
    )


if __name__ == "__main__":
    main()
