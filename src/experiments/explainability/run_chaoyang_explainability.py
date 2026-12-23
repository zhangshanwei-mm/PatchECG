"""Recreate the historical Figure 10 Gradient SHAP analysis, separate from AF testing."""
import argparse
from pathlib import Path
import sys

import numpy as np
import shap
import torch

from run_pm_explainability import normalize_shap_result, plot_patch_scores
import patchecg_paths as paths

sys.path.insert(0, str(paths.SRC / "experiments/chaoyang"))
from exp_common import load_chaoyang
from train_models import build_patchecg


def encode(x, encoder):
    patches = x.transpose(1, 2)[:, :, :960].reshape(-1, 12, 15, 64)
    absent = patches.isnan().all(dim=-1)
    signal = torch.nan_to_num(patches, nan=0.).reshape(-1, 64)
    # case_patch_score.py filled NaNs before computing channel 2. Preserve
    # this legacy convention for Figure 10 only. The AF experiment is separate.
    features = encoder(torch.stack((signal, torch.ones_like(signal)), dim=1))
    return features.reshape(-1, 12, 15, 768).masked_fill(absent[..., None], 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=paths.ARCHIVE /
                        "ours/src/case_study/attention2_2/checkpoint_29.pth")
    parser.add_argument("--out", type=Path, default=paths.OUTPUT / "explainability/chaoyang")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nsamples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--limit", type=int, default=400, help="Use <400 for debugging only")
    parser.add_argument("--plot", type=int, nargs="*", default=[], help="Zero-based case indices")
    args = parser.parse_args()
    if not 1 <= args.limit <= 400 or any(i < 0 or i >= args.limit for i in args.plot):
        parser.error("Check the number of cases and plot indices")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "patch_scores.npz"
    if target.exists():
        raise FileExistsError(target)
    x = torch.from_numpy(load_chaoyang()["signals"][:args.limit])
    encoder, classifier = build_patchecg()
    state = torch.load(args.checkpoint, map_location="cpu")
    for model, key in [(encoder, "model1"), (classifier, "model2")]:
        model.load_state_dict(state[key], strict=True)
        model.to(args.device).eval()
    with torch.no_grad():
        z = torch.cat([encode(batch.to(args.device), encoder) for batch in x.split(1)])
        scores = torch.sigmoid(classifier(z)).cpu().numpy()
    explainer = shap.GradientExplainer(classifier, z)
    values = explainer.shap_values(z, nsamples=args.nsamples, rseed=args.seed)
    values = normalize_shap_result(values, args.limit)
    patches = values.sum(axis=-1, dtype=np.float64).astype(np.float32)
    np.savez_compressed(target, patch_scores=patches, scores=scores, shap_values=values)
    for i in args.plot:
        plot_patch_scores(x[i, :960].T.numpy(), patches[i], args.out / f"case_{i}.png",
                          f"Case {i}  |  AF score {scores[i, 0]:.3f}", 180)


if __name__ == "__main__":
    main()
