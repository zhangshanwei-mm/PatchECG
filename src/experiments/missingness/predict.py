#!/usr/bin/env python3
"""Predict one PTB-XL fold, method and figure for the revised bootstrap pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

import exp_common as ec
import evaluate_models as ev
import patchecg_paths as paths

METHODS = {**ev.GROUP_TO_MODEL, "simmtm": "SimMTM", "knn": "SimMTM-KNN", "saits": "SimMTM-SAITS"}
DIGITIZED = ("with_II", "strict_3x4")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    experiment = parser.add_mutually_exclusive_group(required=True)
    experiment.add_argument("--figure", type=int, choices=(5, 6, 7, 8))
    experiment.add_argument("--encoder-study", action="store_true",
                            help="Seven-layout comparison of the three encoders (new evaluation for Table 2)")
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    parser.add_argument("--checkpoint", type=Path, help="Classifier checkpoint for the selected method/fold")
    parser.add_argument("--imputer", type=Path, help="Fold-specific SAITS weights for --method saits")
    parser.add_argument("--inputs", type=Path, default=paths.OUTPUT / "digitized/inputs",
                        help="Digitized Figure 8 input directory containing foldN.npz")
    parser.add_argument("--output", type=Path, required=True, help="Root for --predictions in bootstrap.py")
    parser.add_argument("--limit", type=int, help="Smoke test only. Writes under a separate smoke/ subdirectory.")
    args = parser.parse_args()
    if args.encoder_study:
        if args.method not in ("projection", "net1d", "ecgfounder"):
            parser.error("The encoder study uses projection, net1d or ecgfounder")
        args.figure = 5
    elif args.figure in (5, 8) and args.method in ("projection", "ecgfounder"):
        parser.error("Figures 5 and 8 use only the Net1D variant of PatchECG")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.method == "saits" and args.imputer is None:
        if args.figure in (5, 6):
            parser.error("Provide --imputer for the Figure 5/6 fold-specific SAITS checkpoint")
        args.imputer = paths.OUTPUT / f"baseline/SimMTM1000/saits/fold{args.fold}.pt"
    if args.imputer is not None and args.method != "saits":
        parser.error("--imputer is only used with --method saits")
    return args


def destinations(args):
    method = METHODS[args.method]
    if args.method == "net1d":
        method = {5: "PatchECG-Net1D", 8: "Ours"}.get(args.figure, method)
    root = args.output if args.limit is None else args.output / "smoke"
    if args.encoder_study:
        return {"": root / "encoder_study" / args.method / f"fold{args.fold}.npz"}
    folder = "Figure7_with_SAITS" if args.figure == 7 else f"Figure{args.figure}"
    modes = DIGITIZED if args.figure == 8 else ("",)
    return {mode: root / folder / "result" / method / mode / f"fold{args.fold}.npz" for mode in modes}


def layouts():
    """Return observed cells in the six fixed Figure 5 layouts, in reporting order."""
    masks = np.zeros((6, 1000, 12), dtype=bool)
    for i in range(4):
        masks[0, 250*i:250*(i+1), 3*i:3*(i+1)] = True
    masks[1] = masks[0]
    masks[1, :, 1] = True
    masks[2] = masks[1]
    masks[2, :, 6] = True
    masks[3, :500, :6] = True
    masks[3, 500:, 6:] = True
    masks[4] = masks[3]
    masks[4, :, 1] = True
    masks[5] = True
    return masks


@torch.inference_mode()
def raw_scores(group, model, masked, device):
    """Medformer/TimeXer were trained on raw amplitudes in the revised experiments."""
    outputs = []
    marks = ev.time_mark(device) if group == "timexer" else None
    for (batch,) in ev.batches_tensor(np.nan_to_num(masked, nan=0.0), 16):
        x = batch.to(device).float()
        marker = (torch.ones(len(x), 1000, device=device) if group == "medformer"
                  else marks.unsqueeze(0).expand(len(x), -1, -1))
        outputs.append(torch.sigmoid(model(x, marker, None, None)).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def load_predictor(args, arrays, split):
    group, fold, device = args.method, args.fold, torch.device(args.device)
    kwargs = {"checkpoint": args.checkpoint} if args.checkpoint is not None else {}
    if group in ("net1d", "projection", "ecgfounder"):
        encoder, classifier, _ = ev.load_ours(group, fold, device, **kwargs)
        return lambda x: ev.predict_ours(group, encoder, classifier, x, device)
    if group in ("medformer", "timexer"):
        model, _, _ = ev.load_medformer_or_timexer(group, fold, device, **kwargs)
        return lambda x: raw_scores(group, model, x, device)
    if group in ("brits", "grud"):
        model, _, _ = getattr(ev, "load_" + group)(fold, device, **kwargs)
        return lambda x: getattr(ev, "predict_" + group)(model, x, device)

    sys.path.insert(0, str(paths.BASELINE / "SimMTM1000"))
    import eval1000 as sim

    model, classifier, _, _ = sim.load_simmtm(fold, device, **kwargs)
    if group == "knn":
        bank = sim.prepare_knn_training(arrays["signals"], split["train"], device)
    elif group == "saits":
        ec.add_sys_path(ec.SAITS_ROOT)
        from train_saits8 import build
        cp = torch.load(args.imputer, map_location="cpu")
        if (cp["fold"], cp["test_strat_fold"], cp["patient_overlap"]) != (fold, 2 * fold, 0):
            raise ValueError("Expected SAITS weights fitted without patients from this test fold")
        imputer = build(device)
        imputer.load_state_dict(cp["state_dict"], strict=True)
        imputer.eval()

    def predict(masked):
        if group == "knn":
            values = sim.simmtm_knn_input(masked, *bank, device)
        elif group == "saits" and not (args.figure == 5 and np.isfinite(masked).all()):
            values = sim.simmtm_saits_input(masked, imputer, device)
        else:
            values = sim.simmtm_zero_input(masked)
        return sim.predict_simmtm(model, classifier, values, device)

    return predict


def digitized_inputs(args, paired):
    path = args.inputs / f"fold{args.fold}.npz"
    n = len(paired["source_indices"])
    with np.load(path, allow_pickle=False) as data:
        for key, expected in paired.items():
            if not np.array_equal(data[key][:n], expected):
                raise ValueError(f"Misaligned {key} in {path}")
        x = np.asarray(data["signals"][:n], dtype=np.float32)
    if x.shape != (n, 1000, 12) or not np.array_equal(np.isfinite(x), np.broadcast_to(layouts()[1], x.shape)):
        raise ValueError(f"Expected the digitized 3x4 + II layout in {path}")
    yield "with_II", x
    x[:, 250:, 1] = np.nan
    yield "strict_3x4", x


def evaluate(args, arrays, split, paired, predict):
    if args.figure == 8:
        for mode, x in digitized_inputs(args, paired):
            yield mode, dict(scores=predict(x))
        return

    indices = paired["source_indices"]
    raw = np.asarray(arrays["signals"][indices], dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Expected complete signals before applying synthetic missingness")
    if args.figure == 5:
        rng = np.random.RandomState(20260923 + args.fold)
        rng.choice(6, len(split["validation"]))  # The validation pass consumes these draws first.
        choices = rng.choice(6, len(indices)).astype(np.int8)
        scores = np.stack([predict(np.where(mask, raw, np.float32(np.nan))) for mask in layouts()])
        random_scores = scores[choices, np.arange(len(indices))]
        yield "", dict(scores=np.concatenate([scores, random_scores[None]]), random_layout=choices)
        return

    if args.figure == 6:
        key, levels, mask = "percent", ec.SPATIAL_CONDITIONS, ec.apply_spatial_blackout
    else:
        key, levels, mask = "missing_leads", ec.LEAD_CONDITIONS, ec.apply_whole_lead_missing
    scores, signatures = [], []
    for level in levels:
        x, metadata = mask(raw, indices, level)
        scores.append(predict(x))
        signatures.append(metadata["mask_sha256"])
    yield "", {key: np.array(levels), "mask_sha256": signatures, "scores": np.stack(scores)}


def main():
    args = parse_args()
    outputs = destinations(args)
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(f"Refusing to replace existing scores: {path}")
    ec.set_seed(ec.MASK_SEED + args.fold)
    torch.backends.cuda.matmul.allow_tf32 = True
    arrays = ec.load_cache()
    split = ec.split_indices(arrays["labels"], arrays["folds"], args.fold)
    indices = split["test"][:args.limit]
    paired = dict(source_indices=indices, ecg_ids=arrays["ecg_ids"][indices],
                  labels=arrays["labels"][indices].astype(np.uint8))
    predict = load_predictor(args, arrays, split)
    results = dict(evaluate(args, arrays, split, paired, predict))
    for mode, data in results.items():
        scores = data["scores"]
        if (scores.shape[-2:] != paired["labels"].shape or scores.dtype != np.float32
                or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1):
            raise ValueError(f"Invalid score array for {args.method}, mode {mode}")
        path = outputs[mode]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **paired, **data)
        print(f"Saved {scores.shape} to {path}")


if __name__ == "__main__":
    main()
