"""Recompute external-cohort tables using fixed predictions and paired draws."""

import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from . import chaoyang, pm
else:
    import chaoyang
    import pm


def write_tables(tables, output, reference=None):
    """Compare against independent archived outputs only after all computations."""
    for name, frame in tables.items():
        if reference:
            previous = pd.read_csv(reference / name, float_precision="round_trip")
            pd.testing.assert_frame_equal(
                previous, frame, check_dtype=False, check_exact=False, atol=2e-12, rtol=0,
                obj=name,
            )
        frame.to_csv(output / name, index=False, float_format="%.16g", mode="x")
    print(f"{len(tables)} tables {'verified and ' if reference else ''}saved in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True,
                        help="Directory containing PM/ and Chaoyang/ predictions")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--cohort", choices=("pm", "chaoyang", "both"), default="both")
    parser.add_argument("--pm-metadata", type=Path, help="PM-ECG-ID data.csv")
    parser.add_argument("--ptbxl-metadata", type=Path, help="PTB-XL ptbxl_database.csv")
    parser.add_argument("--chaoyang-ids", type=Path, help="Folder with AF_200.csv and naf_0.csv")
    parser.add_argument("--include-scale", action="store_true",
                        help="Also analyze the separate Chaoyang scale_0p001 predictions")
    parser.add_argument("--verify", action="store_true",
                        help="Check every output against the archived final tables")
    args = parser.parse_args()
    if args.cohort != "chaoyang" and not (args.pm_metadata and args.ptbxl_metadata):
        parser.error("PM requires --pm-metadata and --ptbxl-metadata")
    if args.cohort != "pm" and not args.chaoyang_ids:
        parser.error("Chaoyang requires --chaoyang-ids")
    if args.cohort == "pm" and args.include_scale:
        parser.error("--include-scale applies only to Chaoyang")
    if args.out.exists():
        parser.error("--out must be a new directory")

    def export(tables, subdir, original):
        target = args.out / subdir
        target.mkdir(mode=0o700, parents=True, exist_ok=False)
        write_tables(tables, target, original if args.verify else None)

    if args.cohort != "chaoyang":
        base = args.revision / "PM"
        export(pm.calculate(base, args.pm_metadata, args.ptbxl_metadata),
               "PM", base / "result/Table3_final")
    if args.cohort != "pm":
        base = args.revision / "Chaoyang"
        for panel in (["", "scale_0p001"] if args.include_scale else [""]):
            export(chaoyang.calculate(base / "table" / panel, args.chaoyang_ids),
                   Path("Chaoyang") / panel, base / "result/Table4_final" / panel)


if __name__ == "__main__":
    main()
