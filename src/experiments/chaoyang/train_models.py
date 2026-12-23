#!/usr/bin/env python3
"""Train one binary-AF model for one PTB-XL fold and select its threshold."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from exp_common import (
    BASE_SEED,
    FOLD_SPLITS,
    FOUNDER_CHECKPOINT,
    FOUNDER_ROOT,
    IndexedDataset,
    MEDFORMER_ROOT,
    OURS_SOURCE,
    SIMMTM_ROOT,
    TIMEXER_ROOT,
    TRAINING_ROOT,
    add_sys_path,
    apply_layouts,
    atomic_torch_save,
    atomic_write_json,
    binary_metrics,
    checkpoint_path,
    ensure_directories,
    find_threshold,
    fixed_layout_ids,
    load_ptbxl,
    normalize_observed_torch,
    random_segment_mask,
    set_seed,
    split_indices,
    state_to_cpu,
)


MODEL_CHOICES = ("patchecg", "ecgfounder", "simmtm", "medformer", "timexer")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES)
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def balanced_subset(indices: np.ndarray, labels: np.ndarray, per_class: int = 32) -> np.ndarray:
    y = np.asarray(labels).reshape(-1)
    positives = indices[y[indices] == 1][:per_class]
    negatives = indices[y[indices] == 0][:per_class]
    return np.concatenate((positives, negatives)).astype(np.int64)


def make_loader(
    signals: np.ndarray,
    labels: np.ndarray,
    indices: Sequence[int],
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        IndexedDataset(signals, labels, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def build_patchecg() -> Tuple[torch.nn.Module, torch.nn.Module]:
    add_sys_path(OURS_SOURCE)
    from code_v5_eval import Net1D
    from my_transformer import VisionTransformer_2dembedding_v2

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
        n_classes=768,
    )
    classifier = VisionTransformer_2dembedding_v2(
        embed_dim=768,
        depth=3,
        num_heads=8,
        representation_size=None,
        num_classes=1,
        num_patch=15,
        channel=12,
        drop_ratio=0.0,
        attn_drop_ratio=0.0,
        drop_path_ratio=0.0,
    )
    return encoder.float(), classifier.float()


def patch_forward(
    encoder: torch.nn.Module,
    classifier: torch.nn.Module,
    signals: torch.Tensor,
    zero_patch_if_any_missing: bool = False,
) -> torch.Tensor:
    # signals: [B,1000,12], with NaN denoting values unavailable to the model.
    patches = signals.transpose(1, 2)[:, :, :960].contiguous().view(-1, 12, 15, 64)
    missing_values = ~torch.isfinite(patches)
    # The published AF training code drops a boundary patch whenever any sample
    # is masked. Validation/inference drops only fully unavailable patches.
    missing_patches = (
        missing_values.any(dim=-1)
        if zero_patch_if_any_missing
        else missing_values.all(dim=-1)
    )
    observed_channel = (~missing_values).to(patches.dtype)
    signal_channel = torch.nan_to_num(patches, nan=0.0, posinf=0.0, neginf=0.0)
    batch = len(patches)
    encoded = encoder(
        torch.stack(
            (signal_channel.reshape(-1, 64), observed_channel.reshape(-1, 64)),
            dim=1,
        )
    ).reshape(batch, 12, 15, 768)
    encoded = encoded.masked_fill(missing_patches.unsqueeze(-1), 0.0)
    return classifier(encoded).reshape(-1)


def build_ecgfounder(device: torch.device) -> torch.nn.Module:
    add_sys_path(FOUNDER_ROOT)
    from finetune_model import ft_12lead_ECGFounder

    return ft_12lead_ECGFounder(device, FOUNDER_CHECKPOINT, 1, linear_prob=False).float()


def medformer_config() -> SimpleNamespace:
    return SimpleNamespace(
        task_name="my_classification",
        seq_len=1000,
        pred_len=0,
        enc_in=12,
        num_class=1,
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


def timexer_config() -> SimpleNamespace:
    return SimpleNamespace(
        task_name="my_classificaion",
        features="M",
        seq_len=1000,
        pred_len=0,
        enc_in=12,
        num_class=1,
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


def build_medformer() -> torch.nn.Module:
    add_sys_path(MEDFORMER_ROOT)
    from models.Medformer import Model

    return Model(medformer_config()).float()


def build_timexer() -> torch.nn.Module:
    add_sys_path(TIMEXER_ROOT)
    from models.TimeXer import Model

    config = timexer_config()
    model = Model(config).float()
    # This repository fork hard-codes 23 outputs inside FlattenHead_cls instead
    # of consulting configs.num_class. Replace only that final affine layer so
    # the architecture is a genuine binary-AF classifier.
    model.cla_head.linear = torch.nn.Linear(
        model.cla_head.linear.in_features, config.num_class
    )
    return model


def time_mark(device: torch.device) -> torch.Tensor:
    axis = -0.5 + np.arange(1000, dtype=np.float32) / 999.0
    return torch.from_numpy(np.tile(axis[:, None], (1, 4))).to(device)


def standard_spec(model_name: str) -> Dict[str, object]:
    return {
        # The original PatchECG AF recipe trains all 30 epochs. Its masked-data
        # learning curve can improve late, so a short generic patience window
        # would stop valid folds before that phase.
        "patchecg": {
            "epochs": 30,
            "batch_size": 128,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "patience": 30,
            "lr_patience": 10,
            "loss": "unweighted BCEWithLogitsLoss (original AF recipe)",
            "scheduler": "original epoch-driven 0.1 decay at epochs 12 and 23",
        },
        "ecgfounder": {"epochs": 20, "batch_size": 32, "learning_rate": 1e-4, "weight_decay": 1e-4, "patience": 6, "lr_patience": 2},
        "medformer": {"epochs": 30, "batch_size": 16, "learning_rate": 1e-4, "weight_decay": 0.0, "patience": 6, "lr_patience": 2},
        "timexer": {"epochs": 10, "batch_size": 16, "learning_rate": 1e-4, "weight_decay": 0.0, "patience": 4, "lr_patience": 2},
    }[model_name]


def prepare_standard_input(
    model_name: str,
    signals: torch.Tensor,
    source_indices: torch.Tensor,
    training: bool,
    fold: int,
    mask_generator: torch.Generator,
) -> torch.Tensor:
    if model_name == "patchecg":
        if training:
            return random_segment_mask(signals, mask_generator)
        layout_ids = torch.from_numpy(fixed_layout_ids(21799, BASE_SEED + fold))[source_indices.long()]
        return apply_layouts(signals, layout_ids)
    normalized = normalize_observed_torch(signals)
    return torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)


def standard_logits(
    model_name: str,
    modules: Mapping[str, torch.nn.Module],
    signals: torch.Tensor,
    mark: torch.Tensor | None,
    patchecg_training_mask_policy: bool = False,
) -> torch.Tensor:
    if model_name == "patchecg":
        return patch_forward(
            modules["encoder"],
            modules["classifier"],
            signals,
            zero_patch_if_any_missing=patchecg_training_mask_policy,
        )
    if model_name == "ecgfounder":
        return modules["model"](signals.transpose(1, 2)).reshape(-1)
    if model_name == "medformer":
        padding = torch.ones((len(signals), 1000), device=signals.device)
        return modules["model"](signals, padding, None, None).reshape(-1)
    marks = mark.unsqueeze(0).expand(len(signals), -1, -1)
    return modules["model"](signals, marks, None, None).reshape(-1)


@torch.inference_mode()
def validate_standard(
    model_name: str,
    modules: Mapping[str, torch.nn.Module],
    loader: DataLoader,
    device: torch.device,
    fold: int,
    mask_generator: torch.Generator,
    mark: torch.Tensor | None,
) -> Tuple[np.ndarray, np.ndarray]:
    for module in modules.values():
        module.eval()
    labels: List[np.ndarray] = []
    scores: List[np.ndarray] = []
    for signal, target, source in loader:
        signal = prepare_standard_input(model_name, signal.float(), source, False, fold, mask_generator)
        signal = signal.to(device, non_blocking=True)
        logits = standard_logits(model_name, modules, signal, mark)
        labels.append(target.numpy())
        scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(labels), np.concatenate(scores)


def train_standard(
    model_name: str,
    fold: int,
    arrays: Mapping[str, np.ndarray],
    split: Mapping[str, np.ndarray],
    device: torch.device,
    num_workers: int,
    smoke_test: bool,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    spec = dict(standard_spec(model_name))
    if smoke_test:
        spec.update(epochs=1, patience=1)
    if model_name == "patchecg":
        encoder, classifier = build_patchecg()
        modules = {"encoder": encoder.to(device), "classifier": classifier.to(device)}
    elif model_name == "ecgfounder":
        modules = {"model": build_ecgfounder(device).to(device)}
    elif model_name == "medformer":
        modules = {"model": build_medformer().to(device)}
    else:
        modules = {"model": build_timexer().to(device)}

    parameters = [parameter for module in modules.values() for parameter in module.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=float(spec["learning_rate"]), weight_decay=float(spec["weight_decay"]))
    if model_name == "patchecg":
        # Exact deterministic equivalent of the original code's
        # ReduceLROnPlateau(mode="min", factor=0.1, patience=10) stepped with
        # the monotonically increasing zero-based epoch index.
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[12, 23], gamma=0.1
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=int(spec["lr_patience"]),
            min_lr=1e-6,
        )
    train_labels = np.asarray(arrays["labels"]).reshape(-1)[split["train"]]
    positives = float(train_labels.sum())
    imbalance_ratio = torch.tensor(
        [(len(train_labels) - positives) / max(positives, 1.0)], device=device
    )
    if model_name == "patchecg":
        effective_positive_weight = 1.0
        criterion = torch.nn.BCEWithLogitsLoss()
    else:
        effective_positive_weight = float(imbalance_ratio.item())
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=imbalance_ratio)
    train_loader = make_loader(
        arrays["signals"], arrays["labels"], split["train"], int(spec["batch_size"]), True,
        BASE_SEED + fold, device, num_workers,
    )
    validation_loader = make_loader(
        arrays["signals"], arrays["labels"], split["validation"], max(int(spec["batch_size"]), 64), False,
        BASE_SEED + fold, device, num_workers,
    )
    mask_generator = torch.Generator()
    mask_generator.manual_seed(BASE_SEED * 10 + fold)
    mark = time_mark(device) if model_name == "timexer" else None
    best_auc = -np.inf
    best_epoch = 0
    best_state: Dict[str, Dict[str, torch.Tensor]] | None = None
    best_validation: Tuple[np.ndarray, np.ndarray] | None = None
    history = []
    bad_epochs = 0
    started = time.time()
    for epoch in range(1, int(spec["epochs"]) + 1):
        epoch_started = time.time()
        for module in modules.values():
            module.train()
        losses = []
        for batch_index, (signal, target, source) in enumerate(train_loader):
            signal = prepare_standard_input(model_name, signal.float(), source, True, fold, mask_generator)
            signal = signal.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = standard_logits(
                model_name,
                modules,
                signal,
                mark,
                patchecg_training_mask_policy=(model_name == "patchecg"),
            )
            loss = criterion(logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 4.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if smoke_test and batch_index >= 1:
                break
        val_y, val_score = validate_standard(model_name, modules, validation_loader, device, fold, mask_generator, mark)
        val_auc = float(roc_auc_score(val_y, val_score))
        if model_name == "patchecg":
            scheduler.step()
        else:
            scheduler.step(val_auc)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_auroc": val_auc,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seconds": float(time.time() - epoch_started),
        }
        history.append(record)
        print(
            f"{model_name} fold={fold} epoch={epoch}/{spec['epochs']} loss={record['train_loss']:.6f} "
            f"val_auroc={val_auc:.6f} lr={record['learning_rate']:.2e} seconds={record['seconds']:.1f}",
            flush=True,
        )
        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {name: state_to_cpu(module) for name, module in modules.items()}
            best_validation = (val_y.copy(), val_score.copy())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= int(spec["patience"]):
            print(f"EARLY STOP {model_name} fold={fold} epoch={epoch}", flush=True)
            break
    if best_state is None or best_validation is None:
        raise RuntimeError("Training did not produce a valid validation result")
    threshold = find_threshold(*best_validation)
    val_metrics = binary_metrics(*best_validation, threshold)
    payload: Dict[str, object] = {
        "complete": True,
        "model": model_name,
        "fold": fold,
        "states": best_state,
        "threshold": threshold,
        "validation_metrics": val_metrics,
        "best_epoch": best_epoch,
        "best_validation_auroc": best_auc,
        "training": {
            **spec,
            "seed": BASE_SEED + fold,
            "class_weight_positive": effective_positive_weight,
            "observed_training_imbalance_ratio": float(imbalance_ratio.item()),
            "patchecg_training_patch_policy": (
                "zero encoded patch if any of its 64 samples is missing"
                if model_name == "patchecg"
                else None
            ),
            "train_records": int(len(split["train"])),
            "validation_records": int(len(split["validation"])),
            "held_out_internal_test_records": int(len(split["test"])),
            "validation_fold": FOLD_SPLITS[fold][0],
            "internal_test_fold": FOLD_SPLITS[fold][1],
            "elapsed_seconds": float(time.time() - started),
            "history": history,
        },
    }
    summary = {key: value for key, value in payload.items() if key != "states"}
    return payload, summary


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


def build_simmtm_inputs(signals: np.ndarray, indices: np.ndarray, batch_size: int = 512) -> np.ndarray:
    output = np.empty((len(indices), 1, 178), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        stop = min(start + batch_size, len(indices))
        values = torch.from_numpy(np.asarray(signals[indices[start:stop]], dtype=np.float32).copy())
        normalized = normalize_observed_torch(values)
        normalized = torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        output[start:stop, 0, :] = normalized[:, :178, 0].numpy()
    return output


def import_simmtm():
    add_sys_path(SIMMTM_ROOT / "code")
    add_sys_path(SIMMTM_ROOT)
    from config_files.SleepEEG_Configs import Config
    from model import TFC, target_classifier
    from utils.augmentations import data_transform_masked4cl

    return TFC, target_classifier, Config, data_transform_masked4cl


@torch.inference_mode()
def validate_simmtm(model, classifier, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    classifier.eval()
    labels = []
    scores = []
    for data, target in loader:
        features, _ = model(data.float().to(device, non_blocking=True))
        logits = classifier(features).reshape(-1)
        labels.append(target.numpy())
        scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(labels), np.concatenate(scores)


def train_simmtm(
    fold: int,
    arrays: Mapping[str, np.ndarray],
    split: Mapping[str, np.ndarray],
    device: torch.device,
    num_workers: int,
    smoke_test: bool,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    TFC, TargetClassifier, Config, transform_masked = import_simmtm()
    configs = Config()
    configs.num_classes_target = 1
    args = simmtm_arguments()
    pretrain_epochs = 1 if smoke_test else 10
    finetune_epochs = 1 if smoke_test else 300
    started = time.time()
    train_input = build_simmtm_inputs(arrays["signals"], split["train"])
    validation_input = build_simmtm_inputs(arrays["signals"], split["validation"])
    all_labels = np.asarray(arrays["labels"]).reshape(-1).astype(np.float32)
    train_targets = all_labels[split["train"]]
    validation_targets = all_labels[split["validation"]]
    train_dataset = TensorDataset(torch.from_numpy(train_input), torch.from_numpy(train_targets))
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(validation_input), torch.from_numpy(validation_targets)),
        batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    pretrain_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, drop_last=True, num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model = TFC(configs, args).to(device)
    pre_optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(configs.beta1, configs.beta2))
    pre_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(pre_optimizer, T_max=pretrain_epochs)
    pre_history = []
    for epoch in range(1, pretrain_epochs + 1):
        epoch_started = time.time()
        model.train()
        losses = []
        for batch_index, (data, _) in enumerate(pretrain_loader):
            pre_optimizer.zero_grad(set_to_none=True)
            masked, _ = transform_masked(data, 0.5, 3, 3)
            combined = torch.cat((data, masked), dim=0).float().to(device, non_blocking=True)
            loss, _, _ = model(combined, pretrain=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            pre_optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if smoke_test and batch_index >= 1:
                break
        pre_scheduler.step()
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": float(time.time() - epoch_started)}
        pre_history.append(record)
        print(f"simmtm fold={fold} pretrain={epoch}/{pretrain_epochs} loss={record['loss']:.6f} seconds={record['seconds']:.1f}", flush=True)

    classifier = TargetClassifier(configs).to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(classifier.parameters()), lr=1e-4,
        betas=(configs.beta1, configs.beta2),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6)
    positives = float(train_targets.sum())
    pos_weight = torch.tensor([(len(train_targets) - positives) / max(positives, 1.0)], device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    finetune_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, drop_last=True, num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    best_auc = -np.inf
    best_epoch = 0
    best_model_state = None
    best_classifier_state = None
    best_validation = None
    history = []
    bad_epochs = 0
    for epoch in range(1, finetune_epochs + 1):
        epoch_started = time.time()
        model.train()
        classifier.train()
        losses = []
        for batch_index, (data, target) in enumerate(finetune_loader):
            data = data.float().to(device, non_blocking=True)
            target = target.float().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            features, _ = model(data)
            logits = classifier(features).reshape(-1)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(classifier.parameters()), 4.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if smoke_test and batch_index >= 1:
                break
        val_y, val_score = validate_simmtm(model, classifier, validation_loader, device)
        val_auc = float(roc_auc_score(val_y, val_score))
        scheduler.step(val_auc)
        record = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "validation_auroc": val_auc,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seconds": float(time.time() - epoch_started),
        }
        history.append(record)
        if epoch == 1 or epoch % 5 == 0 or epoch == finetune_epochs:
            print(
                f"simmtm fold={fold} finetune={epoch}/{finetune_epochs} loss={record['loss']:.6f} "
                f"val_auroc={val_auc:.6f} seconds={record['seconds']:.1f}", flush=True,
            )
        if val_auc > best_auc + 1e-6:
            best_auc = val_auc
            best_epoch = epoch
            best_model_state = state_to_cpu(model)
            best_classifier_state = state_to_cpu(classifier)
            best_validation = (val_y.copy(), val_score.copy())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= 15:
            print(f"EARLY STOP simmtm fold={fold} epoch={epoch}", flush=True)
            break
    if best_model_state is None or best_classifier_state is None or best_validation is None:
        raise RuntimeError("SimMTM training produced no valid checkpoint")
    threshold = find_threshold(*best_validation)
    payload: Dict[str, object] = {
        "complete": True,
        "model": "simmtm",
        "fold": fold,
        "model_state": best_model_state,
        "classifier_state": best_classifier_state,
        "threshold": threshold,
        "validation_metrics": binary_metrics(*best_validation, threshold),
        "best_epoch": best_epoch,
        "best_validation_auroc": best_auc,
        "training": {
            "seed": BASE_SEED + fold,
            "pretrain_epochs": pretrain_epochs,
            "finetune_max_epochs": finetune_epochs,
            "pretrain_learning_rate": 1e-4,
            "finetune_learning_rate": 1e-4,
            "batch_size": 32,
            "class_weight_positive": float(pos_weight.item()),
            "train_records": int(len(split["train"])),
            "validation_records": int(len(split["validation"])),
            "held_out_internal_test_records": int(len(split["test"])),
            "validation_fold": FOLD_SPLITS[fold][0],
            "internal_test_fold": FOLD_SPLITS[fold][1],
            "elapsed_seconds": float(time.time() - started),
            "pretrain_history": pre_history,
            "finetune_history": history,
        },
    }
    summary = {key: value for key, value in payload.items() if key not in ("model_state", "classifier_state")}
    return payload, summary


def main() -> None:
    args = parse_args()
    ensure_directories()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable: {args.device}")
    set_seed(BASE_SEED + args.fold, deterministic=args.model != "simmtm")
    arrays = load_ptbxl("r")
    split = split_indices(arrays["folds"], args.fold)
    if args.smoke_test:
        split = dict(split)
        split["train"] = balanced_subset(split["train"], arrays["labels"])
        split["validation"] = balanced_subset(split["validation"], arrays["labels"])
    output = checkpoint_path(args.model, args.fold)
    if output.is_file() and not args.force and not args.smoke_test:
        existing = torch.load(output, map_location="cpu")
        if existing.get("complete") is True:
            print(f"SKIP complete checkpoint {output}", flush=True)
            return
    print(
        f"START model={args.model} fold={args.fold} device={device} "
        f"train={len(split['train'])} validation={len(split['validation'])} test_held_out={len(split['test'])}",
        flush=True,
    )
    if args.model == "simmtm":
        payload, summary = train_simmtm(args.fold, arrays, split, device, args.num_workers, args.smoke_test)
    else:
        payload, summary = train_standard(args.model, args.fold, arrays, split, device, args.num_workers, args.smoke_test)
    if args.smoke_test:
        print(f"SMOKE PASS model={args.model} fold={args.fold}", flush=True)
        return
    atomic_torch_save(output, payload)
    atomic_write_json(TRAINING_ROOT / args.model / f"fold{args.fold}.json", summary)
    print(f"COMPLETE model={args.model} fold={args.fold} checkpoint={output}", flush=True)


if __name__ == "__main__":
    main()
