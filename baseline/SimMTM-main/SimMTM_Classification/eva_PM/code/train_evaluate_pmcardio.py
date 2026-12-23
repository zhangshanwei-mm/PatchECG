#!/usr/bin/env python3
"""Retrain one SimMTM PTB-XL fold and evaluate zero/KNN/SAITS PM inputs."""

from __future__ import annotations

import argparse
import gc
import importlib
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Mapping, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from pm_common import (
    _OUTPUT,
    DATA_CSV,
    PTBXL_ROOT,
    SAITS_CHECKPOINT,
    SAITS_ROOT,
    SIMMTM_LENGTH,
    MultiLabelFocalLoss,
    load_ptbxl_fold,
    prepare_external_dataset,
    resolve_device,
    sample_zscore_complete,
    sample_zscore_with_nan,
    save_auroc_outputs,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    code_dir = Path(__file__).resolve().parent
    project_root = code_dir.parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Pretrain/fine-tune one SimMTM PTB-XL fold in memory and evaluate "
            "the same model with zero, KNN, and SAITS PM inputs."
        )
    )
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--output-root", type=Path, default=_OUTPUT / "SimMTM-main/eva_PM")
    parser.add_argument("--ptbxl-root", type=Path, default=PTBXL_ROOT)
    parser.add_argument("--data-csv", type=Path, default=DATA_CSV)
    parser.add_argument("--saits-root", type=Path, default=SAITS_ROOT)
    parser.add_argument("--saits-checkpoint", type=Path, default=SAITS_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--imputation-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pretrain-learning-rate", type=float, default=1e-4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--masking-ratio", type=float, default=0.5)
    parser.add_argument("--positive-nums", type=int, default=3)
    parser.add_argument("--lm", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--knn-neighbors", type=int, default=5)
    parser.add_argument("--knn-train-chunk", type=int, default=512)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def import_simmtm(project_root: Path):
    source_code = project_root / "code"
    for path in (source_code, project_root):
        path_text = str(path.resolve())
        if path_text not in sys.path:
            sys.path.insert(0, path_text)
    model_module = importlib.import_module("model")
    config_module = importlib.import_module("config_files.SleepEEG_Configs")
    augmentation_module = importlib.import_module("utils.augmentations")
    return (
        model_module.TFC,
        model_module.target_classifier,
        config_module.Config,
        augmentation_module.data_transform_masked4cl,
    )


def model_arguments(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        training_mode="pre_train",
        masking_ratio=args.masking_ratio,
        positive_nums=args.positive_nums,
        lm=args.lm,
        temperature=args.temperature,
        pretrain_epoch=args.pretrain_epochs,
        finetune_epoch=args.finetune_epochs,
    )


def prepare_simmtm_training_data(
    x_train: np.ndarray,
    x_validation: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_normalized = sample_zscore_complete(x_train)
    validation_normalized = sample_zscore_complete(x_validation)
    train_input = np.ascontiguousarray(
        np.moveaxis(train_normalized, 1, 2)[:, :1, :SIMMTM_LENGTH]
    )
    validation_input = np.ascontiguousarray(
        np.moveaxis(validation_normalized, 1, 2)[:, :1, :SIMMTM_LENGTH]
    )
    if train_input.shape[1:] != (1, SIMMTM_LENGTH):
        raise ValueError(f"Unexpected SimMTM training input: {train_input.shape}")
    return train_normalized, train_input, validation_input


def pretrain(
    model: torch.nn.Module,
    train_input: np.ndarray,
    train_labels: np.ndarray,
    transform_masked,
    configs,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_input), torch.from_numpy(train_labels)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.pretrain_learning_rate,
        betas=(configs.beta1, configs.beta2),
        weight_decay=0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.pretrain_epochs
    )
    model_args = model_arguments(args)
    for epoch in range(1, args.pretrain_epochs + 1):
        started = time.time()
        losses: List[float] = []
        contrastive_losses: List[float] = []
        reconstruction_losses: List[float] = []
        model.train()
        for data, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            masked, _ = transform_masked(
                data,
                model_args.masking_ratio,
                model_args.lm,
                model_args.positive_nums,
            )
            combined = torch.cat([data, masked], dim=0).float().to(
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
            f"SimMTM fold {args.fold} pretrain epoch {epoch}: "
            f"loss={np.mean(losses):.6f}, cl={np.mean(contrastive_losses):.6f}, "
            f"rb={np.mean(reconstruction_losses):.6f}, "
            f"seconds={time.time() - started:.1f}"
        )


def finetune(
    model: torch.nn.Module,
    classifier: torch.nn.Module,
    validation_input: np.ndarray,
    validation_labels: np.ndarray,
    configs,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    """Follow the original protocol: supervised fitting uses the validation fold."""
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(validation_input), torch.from_numpy(validation_labels)
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model_optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(configs.beta1, configs.beta2),
        weight_decay=0,
    )
    classifier_optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=args.learning_rate,
        betas=(configs.beta1, configs.beta2),
        weight_decay=0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        model_optimizer, T_max=args.finetune_epochs
    )
    criterion = MultiLabelFocalLoss()
    for epoch in range(1, args.finetune_epochs + 1):
        started = time.time()
        losses: List[float] = []
        model.train()
        classifier.train()
        for data, labels in loader:
            data = data.float().to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True)
            model_optimizer.zero_grad(set_to_none=True)
            classifier_optimizer.zero_grad(set_to_none=True)
            features, _ = model(data)
            logits = classifier(features)
            loss = criterion(logits, labels)
            loss.backward()
            model_optimizer.step()
            classifier_optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses))
        # The original trainer passes the epoch loss as the scheduler's epoch value.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scheduler.step(mean_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.finetune_epochs:
            print(
                f"SimMTM fold {args.fold} finetune epoch {epoch}: "
                f"loss={mean_loss:.6f}, seconds={time.time() - started:.1f}"
            )


def predict(
    model: torch.nn.Module,
    classifier: torch.nn.Module,
    model_input: np.ndarray,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    description: str,
) -> np.ndarray:
    if model_input.shape != (700, 1, SIMMTM_LENGTH):
        raise ValueError(f"Unexpected SimMTM PM input: {model_input.shape}")
    loader = DataLoader(
        TensorDataset(torch.from_numpy(model_input)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    scores: List[np.ndarray] = []
    model.eval()
    classifier.eval()
    with torch.inference_mode():
        for (data,) in tqdm(loader, desc=description, mininterval=30.0):
            features, _ = model(data.float().to(device, non_blocking=True))
            scores.append(torch.sigmoid(classifier(features)).cpu().numpy())
    output = np.concatenate(scores).astype(np.float32, copy=False)
    if output.shape != (700, 23):
        raise ValueError(f"Unexpected SimMTM scores: {output.shape}")
    return output


def zero_input(signals: np.ndarray) -> np.ndarray:
    completed = np.nan_to_num(
        sample_zscore_with_nan(signals), nan=0.0, posinf=0.0, neginf=0.0
    )
    return np.ascontiguousarray(
        np.moveaxis(completed, 1, 2)[:, :1, :SIMMTM_LENGTH], dtype=np.float32
    )


def knn_impute_gpu(
    train_normalized: np.ndarray,
    external_signals: np.ndarray,
    device: torch.device,
    neighbors: int,
    train_chunk: int,
) -> np.ndarray:
    """Uniform KNN imputation equivalent to nan-euclidean KNN on complete train data."""
    if neighbors <= 0 or train_chunk <= 0:
        raise ValueError("KNN neighbor and chunk counts must be positive")
    training_cf = np.ascontiguousarray(np.moveaxis(train_normalized, 1, 2))
    external_cf = np.ascontiguousarray(
        np.moveaxis(sample_zscore_with_nan(external_signals), 1, 2)
    )
    train_flat_np = training_cf.reshape(len(training_cf), -1)
    external_flat = external_cf.reshape(len(external_cf), -1).copy()
    if not np.isfinite(train_flat_np).all():
        raise ValueError("KNN training matrix contains missing values")
    if neighbors > len(train_flat_np):
        raise ValueError("KNN neighbor count exceeds training records")

    if device.type != "cuda":
        from sklearn.impute import KNNImputer

        completed = KNNImputer(n_neighbors=neighbors).fit(train_flat_np).transform(
            external_flat
        )
        return completed.reshape(external_cf.shape).astype(np.float32, copy=False)

    train_flat = torch.from_numpy(train_flat_np).to(device)
    finite_masks = np.isfinite(external_flat)
    unique_masks, inverse = np.unique(finite_masks, axis=0, return_inverse=True)
    for group_index, observed_mask in enumerate(unique_masks):
        rows = np.flatnonzero(inverse == group_index)
        if observed_mask.all():
            continue
        observed_indices = np.flatnonzero(observed_mask)
        if len(observed_indices) == 0:
            raise ValueError("A PM record has no observed values for KNN")
        query = torch.from_numpy(
            np.ascontiguousarray(external_flat[rows][:, observed_indices])
        ).to(device)
        observed_tensor = torch.from_numpy(observed_indices).to(device=device, dtype=torch.long)
        query_norm = (query * query).sum(dim=1, keepdim=True)
        best_distances = torch.full(
            (len(rows), neighbors), float("inf"), device=device
        )
        best_indices = torch.zeros(
            (len(rows), neighbors), dtype=torch.long, device=device
        )
        for start in range(0, len(train_flat), train_chunk):
            stop = min(start + train_chunk, len(train_flat))
            candidates = train_flat[start:stop].index_select(1, observed_tensor)
            distances = query_norm + (candidates * candidates).sum(
                dim=1
            ).unsqueeze(0) - 2.0 * query.matmul(candidates.transpose(0, 1))
            distances.clamp_(min=0.0)
            candidate_indices = torch.arange(start, stop, device=device).unsqueeze(0)
            candidate_indices = candidate_indices.expand(len(rows), -1)
            all_distances = torch.cat((best_distances, distances), dim=1)
            all_indices = torch.cat((best_indices, candidate_indices), dim=1)
            best_distances, positions = torch.topk(
                all_distances, k=neighbors, dim=1, largest=False, sorted=False
            )
            best_indices = torch.gather(all_indices, 1, positions)
        neighbor_mean = train_flat[best_indices].mean(dim=1).cpu().numpy()
        missing_indices = np.flatnonzero(~observed_mask)
        external_flat[np.ix_(rows, missing_indices)] = neighbor_mean[:, missing_indices]
        print(
            f"KNN mask group {group_index + 1}/{len(unique_masks)}: "
            f"queries={len(rows)}, observed={len(observed_indices)}"
        )
    del train_flat
    torch.cuda.empty_cache()
    completed = external_flat.reshape(external_cf.shape).astype(np.float32, copy=False)
    if not np.isfinite(completed).all():
        raise ValueError("KNN output contains missing values")
    return completed


def clean_state_dict(state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        normalized = str(key)
        while normalized.startswith("module."):
            normalized = normalized[len("module."):]
        if normalized != "n_averaged":
            cleaned[normalized] = value
    return cleaned


def unwrap_state_dict(checkpoint: object) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"SAITS checkpoint must be a mapping, got {type(checkpoint)!r}")
    for key in ("model_state_dict", "state_dict", "model", "net"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, Mapping):
            return candidate
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise KeyError("Could not locate SAITS state_dict")


def build_saits(
    root: Path, checkpoint_path: Path, device: torch.device
) -> torch.nn.Module:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAITS checkpoint not found: {checkpoint_path}")
    root_text = str(root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    SAITS = importlib.import_module("modeling.saits").SAITS
    model = SAITS(
        n_groups=2,
        n_group_inner_layers=1,
        d_time=1000,
        d_feature=12,
        d_model=256,
        d_inner=128,
        n_head=4,
        d_k=64,
        d_v=64,
        dropout=0.1,
        input_with_mask=True,
        param_sharing_strategy="inner_group",
        MIT=True,
        diagonal_attention_mask=True,
        device=device,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(unwrap_state_dict(checkpoint)), strict=True)
    return model.to(device).eval()


def saits_impute(
    signals: np.ndarray,
    root: Path,
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    observed = np.isfinite(signals).astype(np.float32)
    values = np.nan_to_num(signals, nan=0.0).astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(values), torch.from_numpy(observed)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    model = build_saits(root, checkpoint_path, device)
    output: List[np.ndarray] = []
    with torch.inference_mode():
        for data, mask in tqdm(loader, desc="SAITS PM imputation", mininterval=30.0):
            imputed, _ = model.impute(
                {
                    "X": data.float().to(device, non_blocking=True),
                    "missing_mask": mask.float().to(device, non_blocking=True),
                }
            )
            output.append(imputed.cpu().numpy())
    completed = np.concatenate(output).astype(np.float32, copy=False)
    if completed.shape != signals.shape or not np.isfinite(completed).all():
        raise ValueError(f"Invalid SAITS output: {completed.shape}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return completed


def to_model_input(channel_first: np.ndarray) -> np.ndarray:
    output = np.ascontiguousarray(
        channel_first[:, :1, :SIMMTM_LENGTH], dtype=np.float32
    )
    if output.shape != (700, 1, SIMMTM_LENGTH) or not np.isfinite(output).all():
        raise ValueError(f"Invalid SimMTM model input: {output.shape}")
    return output


def smoke_test(
    model: torch.nn.Module,
    classifier: torch.nn.Module,
    train_input: np.ndarray,
    validation_input: np.ndarray,
    train_normalized: np.ndarray,
    external_signals: np.ndarray,
    transform_masked,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    data = torch.from_numpy(train_input).float()
    masked, _ = transform_masked(data, args.masking_ratio, args.lm, args.positive_nums)
    model.train()
    loss, _, _ = model(torch.cat((data, masked), dim=0).to(device), pretrain=True)
    model.eval()
    classifier.eval()
    with torch.inference_mode():
        features, _ = model(torch.from_numpy(validation_input[:2]).to(device))
        logits = classifier(features)
    zero = zero_input(external_signals)
    knn = knn_impute_gpu(
        train_normalized,
        external_signals[:2],
        device,
        min(args.knn_neighbors, len(train_normalized)),
        args.knn_train_chunk,
    )
    saits = saits_impute(
        external_signals[:2],
        args.saits_root,
        args.saits_checkpoint,
        device,
        min(2, args.imputation_batch_size),
    )
    print(
        "SimMTM smoke test passed: "
        f"pretrain_loss={float(loss.detach().cpu()):.6f}, logits={tuple(logits.shape)}, "
        f"zero={zero.shape}, knn={knn.shape}, saits={saits.shape}"
    )


def main() -> None:
    args = parse_args()
    positive_values = (
        args.pretrain_epochs,
        args.finetune_epochs,
        args.batch_size,
        args.eval_batch_size,
        args.imputation_batch_size,
        args.knn_neighbors,
        args.knn_train_chunk,
    )
    if any(value <= 0 for value in positive_values):
        raise ValueError("Epoch, batch, and KNN arguments must be positive")
    if not args.project_root.is_dir():
        raise FileNotFoundError(f"SimMTM project root not found: {args.project_root}")
    device = resolve_device(args.device)
    set_seed(args.seed, deterministic=False)
    print(f"SimMTM fold {args.fold} using {device}")

    limit = 8 if args.smoke_test else None
    x_train, y_train, x_validation, y_validation = load_ptbxl_fold(
        args.ptbxl_root, args.fold, load_limit=limit
    )
    train_normalized, train_input, validation_input = prepare_simmtm_training_data(
        x_train, x_validation
    )
    del x_train, x_validation
    external_signals, external_labels = prepare_external_dataset(args.data_csv)

    TFC, TargetClassifier, Config, transform_masked = import_simmtm(args.project_root)
    configs = Config()
    if int(configs.TSlength_aligned) != SIMMTM_LENGTH:
        raise ValueError(
            f"Expected TSlength_aligned={SIMMTM_LENGTH}, got {configs.TSlength_aligned}"
        )
    model = TFC(configs, model_arguments(args)).to(device)

    if args.smoke_test:
        classifier = TargetClassifier(configs).to(device)
        smoke_test(
            model,
            classifier,
            train_input,
            validation_input,
            train_normalized,
            external_signals,
            transform_masked,
            args,
            device,
        )
        return

    pretrain(model, train_input, y_train, transform_masked, configs, device, args)
    # The source trainer constructs a fresh backbone at the end of pretraining,
    # loads the final in-memory state, and creates a fresh classifier.
    finetune_model = TFC(configs, model_arguments(args)).to(device)
    finetune_model.load_state_dict(model.state_dict(), strict=True)
    del model
    model = finetune_model
    classifier = TargetClassifier(configs).to(device)
    finetune(
        model,
        classifier,
        validation_input,
        y_validation,
        configs,
        device,
        args,
    )
    del train_input, validation_input, y_train, y_validation
    gc.collect()

    method_inputs: List[Tuple[str, np.ndarray]] = []
    method_inputs.append(("zero", zero_input(external_signals)))

    knn_completed = knn_impute_gpu(
        train_normalized,
        external_signals,
        device,
        args.knn_neighbors,
        args.knn_train_chunk,
    )
    method_inputs.append(("knn", to_model_input(knn_completed)))
    del knn_completed

    saits_completed = saits_impute(
        external_signals,
        args.saits_root,
        args.saits_checkpoint,
        device,
        args.imputation_batch_size,
    )
    saits_normalized = sample_zscore_complete(saits_completed)
    method_inputs.append(
        ("saits", to_model_input(np.moveaxis(saits_normalized, 1, 2)))
    )
    del saits_completed, saits_normalized, train_normalized
    gc.collect()

    for method, model_input in method_inputs:
        scores = predict(
            model,
            classifier,
            model_input,
            device,
            args.eval_batch_size,
            args.num_workers,
            f"SimMTM-{method} fold {args.fold} PM evaluation",
        )
        save_auroc_outputs(
            external_labels,
            scores,
            args.fold,
            args.output_root / method,
            f"SimMTM-{method.upper()}",
            args.dpi,
        )


if __name__ == "__main__":
    main()
