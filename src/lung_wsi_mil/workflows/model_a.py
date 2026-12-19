"""Train original-view AMIL and test one validation-selected fold per split."""

import argparse
from dataclasses import replace
from pathlib import Path

from lung_wsi_mil.experiments.config import ExperimentConfig
from lung_wsi_mil.experiments.pipeline import evaluate_experiment, train_experiment
from lung_wsi_mil.paths import PROJECT_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh external directory.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Training device.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a fresh output directory.")
    training = args.output
    config = ExperimentConfig.from_json(PROJECT_ROOT / "configs/amil-noaug.json")
    train_experiment(
        features=args.features,
        inventory=PROJECT_ROOT / "metadata/dataset_inventory.csv",
        splits=PROJECT_ROOT / "splits",
        output=training,
        config=replace(config, device=args.device or config.device),
    )
    evaluate_experiment(output=training)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
