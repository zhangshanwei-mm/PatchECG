from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import patchecg_paths as paths
D = paths.OUTPUT / "baseline/SimMTM1000"
sys.path.insert(0, str(paths.SRC / "experiments/missingness"))
import os
import time
import warnings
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


def build_simmtm_inputs(
    signals: np.ndarray, indices: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    output = np.empty((len(indices), 1, 1000), dtype=np.float32)
    for start, stop in iter_batches(len(indices), batch_size):
        values = np.asarray(signals[indices[start:stop]], dtype=np.float32)
        means = values.mean(axis=(1, 2), keepdims=True)
        stds = values.std(axis=(1, 2), keepdims=True)
        if np.any(stds <= 1e-8):
            raise ValueError("Constant ECG encountered while preparing SimMTM")
        normalized = (values - means) / stds
        output[start:stop, 0, :] = normalized[:, :, 0]
    return output


def import_simmtm():
    add_sys_path(SIMMTM_ROOT / "code")
    add_sys_path(SIMMTM_ROOT)
    from network1000 import TFC, target_classifier
    from config1000 import Config
    from mask1000 import fast_transform as data_transform_masked4cl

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

    assert train_input.shape==(len(train_indices),1,1000) and validation_input.shape==(len(validation_indices),1,1000)
    model = TFC(configs, args).to(device)
    model.eval()
    with torch.no_grad():
        probe=torch.from_numpy(train_input[:2]).to(device)
        h,z=model(probe)
        assert h.shape==(2,5632) and z.shape==(2,128) and model.head(h).shape==(2,1000)
        print("INPUT VALID",tuple(probe.shape),tuple(h.shape),tuple(model.head(h).shape),flush=True)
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
        assert np.isfinite(losses).all()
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
        assert np.isfinite(mean_loss)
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
        "input_length": 1000, "lead":"I", "encoded_features":5632,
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



if __name__=='__main__':
    import mask1000
    mask1000.check_mask()
    fold=int(sys.argv[1])
    assert 1<=fold<=5
    out=D/'model'/f'fold{fold}.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available()
    set_seed(40,deterministic=False)
    arr=load_cache('r')
    split=split_indices(arr['labels'],arr['folds'],fold)
    train,v,test=[split[n] for n in ('train','validation','test')]
    assert not (set(train)&set(test) or set(v)&set(test) or set(v)&set(train))
    smoke='--smoke' in sys.argv
    if out.exists() and not smoke and not os.environ.get("REDO_TRAIN"):
        old=torch.load(out,map_location='cpu')
        assert old['complete'] and old['training']['input_length']==1000 and old['fold']==fold
        print('Reusing',out)
        sys.exit(0)
    start=time.time()
    print('START',fold,len(train),len(v),len(test),'smoke=',smoke,flush=True)
    model,clf,meta=train_simmtm(fold,arr['signals'],arr['labels'],train,v,torch.device('cuda:0'),0,smoke)
    assert clf.logits.in_features==5632 and clf.logits_simple.out_features==23
    if not smoke:
        state=dict(complete=True,model='simmtm',fold=fold,model_state=model.cpu().state_dict(),classifier_state=clf.cpu().state_dict(),training=meta)
        for k in ('model_state','classifier_state'):
            assert all(torch.isfinite(z).all() for z in state[k].values())
        tmp=out.with_suffix('.part')
        torch.save(state,tmp)
        tmp.replace(out)
    print('COMPLETE',fold,round(time.time()-start,1),'s',torch.cuda.max_memory_allocated()//1024**2,'MiB',flush=True)
