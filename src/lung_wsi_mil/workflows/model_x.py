"""Run four-view AMIL training, matched controls and paired corruption tests."""

import argparse
from dataclasses import replace
from pathlib import Path

from lung_wsi_mil.experiments.config import ExperimentConfig
from lung_wsi_mil.experiments.pipeline import train_experiment
from lung_wsi_mil.paths import PROJECT_ROOT
from lung_wsi_mil.robustness.cache import sidecar_path
from lung_wsi_mil.robustness.conditions import CONDITIONS
from lung_wsi_mil.workflows.robust_ensemble import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--features", type=Path, help="Train from verified KimiaNet features.")
    inputs.add_argument("--training", type=Path, help="Reuse a frozen original-view baseline run.")
    parser.add_argument("--cache", type=Path, required=True, help="Verified corruption sidecars.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh external directory.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Training device.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a fresh output directory.")
    missing = [key for key in CONDITIONS if not sidecar_path(args.cache, key).is_file()]
    if missing:
        parser.error(f"Missing corruption sidecars: {', '.join(missing)}")
    if args.training is not None:
        if args.device is not None:
            parser.error("An existing run already specifies the device.")
        training = args.training
    else:
        training = args.output.with_name(args.output.name + "-training")
        config = ExperimentConfig.from_json(PROJECT_ROOT / "configs/amil-noaug.json")
        train_experiment(
            features=args.features,
            inventory=PROJECT_ROOT / "metadata/dataset_inventory.csv",
            splits=PROJECT_ROOT / "splits",
            output=training,
            config=replace(config, device=args.device or config.device),
        )
    run(baseline=training, cache=args.cache, output=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
