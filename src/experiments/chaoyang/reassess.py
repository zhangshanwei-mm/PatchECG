"""Export AF predictions in the Table 4 layout, with optional amplitude sensitivity."""
from pathlib import Path
import argparse
import sys
import exp_common as ec
import patchecg_paths as paths

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["patchecg", "ecgfounder", "medformer", "simmtm",
                                         "timexer", "brits", "grud"])
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--device", default="cuda:0" if ec.torch.cuda.is_available() else "cpu")
    parser.add_argument("--scale", action="store_true", help="Divide by 1000 for sensitivity analysis only")
    args = parser.parse_args()
    base = paths.OUTPUT / "revision/Chaoyang"
    suffix = "scale_0p001" if args.scale else ""
    ec.ROOT = base
    ec.PREDICTION_ROOT = base / "table" / suffix
    ec.RESULT_ROOT = base / "method" / suffix
    ec.LOG_ROOT = ec.RUNTIME_ROOT = ec.TRAINING_ROOT = ec.RESULT_ROOT / "runtime"
    ec.METHOD_SLUGS = {m: "Ours" if m == "PatchECG" else m for m in ec.METHODS}
    ec.ensure_directories = lambda: [p.mkdir(parents=True, exist_ok=True)
                                     for p in (ec.PREDICTION_ROOT, ec.RESULT_ROOT, ec.RUNTIME_ROOT)]

    def result_files(method, fold):
        slug = ec.METHOD_SLUGS[method]
        return (ec.RESULT_ROOT / slug / f"fold{fold}.json",
                ec.PREDICTION_ROOT / slug / f"fold{fold}.npz")
    ec.result_paths = result_files

    # The original evaluator binds paths at import time.
    import evaluate_models as ev
    if args.scale:
        def load_scaled():
            data = ec.load_chaoyang()
            data["signals"] = data["signals"] / ec.np.float32(1000)
            return data
        ev.load_chaoyang = load_scaled
    for fold in ([args.fold] if args.fold else range(1, 6)):
        sys.argv = [ev.__file__, "--model", args.model, "--device", args.device, "--fold", str(fold)]
        ev.main()


if __name__ == "__main__":
    main()
