"""Render Model X sidecars and compare frozen AMIL runs."""

import argparse
import json
from pathlib import Path

from lung_wsi_mil.robustness.conditions import CONDITIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="Extract one fixed pixel perturbation with KimiaNet.")
    for name in ("features", "inventory", "patch-root", "weights", "output"):
        extract.add_argument(f"--{name}", type=Path, required=True)
    extract.add_argument("--condition", choices=CONDITIONS, required=True)
    extract.add_argument("--batch-size", type=int, default=8)
    extract.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    extract.add_argument("--num-threads", type=int, default=4)
    extract.add_argument(
        "--reuse", action="store_true", help="Validate and reuse a finished condition."
    )

    score = sub.add_parser("compare", help="Evaluate a complete paired corruption suite.")
    for name in ("baseline", "candidate", "cache", "output"):
        score.add_argument(f"--{name}", type=Path, required=True)
    score.add_argument("--partition", choices=("test", "validation"), default="test")
    score.add_argument("--resamples", type=int, default=1000)
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "extract":
            from lung_wsi_mil.robustness.cache import extract_sidecar

            result = extract_sidecar(**args)
        else:
            from lung_wsi_mil.robustness.evaluate import compare

            result = compare(**args)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        parser.exit(2, f"Robustness workflow failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
