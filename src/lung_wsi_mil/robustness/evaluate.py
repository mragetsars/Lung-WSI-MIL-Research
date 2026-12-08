"""Evaluate validation-selected AMIL checkpoints on aligned clean/degraded bags."""

import math
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
import torch

from lung_wsi_mil.experiments.artifacts import (
    atomic_csv,
    atomic_json,
    hash_file,
    load_checkpoint,
    seal_stage,
)
from lung_wsi_mil.experiments.pipeline import (
    _assert_feature_stable,
    _validate_output,
    load_frozen_run,
)
from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.robustness.analysis import paired_intervals, paired_metrics, render_report
from lung_wsi_mil.robustness.cache import sidecar_path, validate_sidecar
from lung_wsi_mil.robustness.cases import example_errors, render_attention_case
from lung_wsi_mil.robustness.conditions import CONDITIONS, SlidePerturbation


def _model(output, config, manifest, seed, fold, checkpoint):
    path = output / "training" / f"seed_{seed}" / f"fold_{fold}" / "best.pt"
    if hash_file(path) != checkpoint:
        raise ValueError(f"{path}: checkpoint differs from the frozen training selection.")
    state = load_checkpoint(path, run_fingerprint=manifest["fingerprint"], seed=seed, fold=fold)
    model = AMIL(attention_dim=config.attention_dim, threshold=config.threshold).to(config.device)
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _forward(model, features, device):
    _sync(device)
    start = perf_counter()
    probability, _, weights = model(features)
    _sync(device)
    return float(probability.item()), weights, (perf_counter() - start) * 1000


def _forward_fields(model_name, prediction, clean, mask, clean_bag, bag, model):
    probability, attention, elapsed = prediction
    clean_probability, original, _ = clean
    # Use the classifier's pre-sigmoid linear layer. The bias cancels in both
    # differences and the two terms sum exactly up to floating point error.
    linear = model.classifier[0]
    clean_logit = linear(original @ clean_bag)
    counterfactual = linear(original @ bag)
    observed = linear(attention @ bag)
    values = {
        "": probability,
        "_clean": clean_probability,
        "_forward_ms": elapsed,
        "_attention_tv": float(0.5 * (attention - original).abs().sum().item()),
        "_feature_shift": float((counterfactual - clean_logit).item()),
        "_attention_shift": float((observed - counterfactual).item()),
        "_clean_affected": float(original[:, mask].sum().item()),
        "_shifted_affected": float(attention[:, mask].sum().item()),
    }
    return {f"{model_name}{suffix}": value for suffix, value in values.items()}


def _checkpoint_pairs(runs, seed, partition, device):
    selected = [next(row for row in run[4]["seeds"] if row["seed"] == seed) for run in runs]
    folds = (None,) if partition == "test" else range(1, 6)
    for common_fold in folds:
        models, lineage = {}, {}
        for role, run, choice in zip(("a", "candidate"), runs, selected, strict=True):
            output, _, config, manifest, *_ = run
            if common_fold is None:
                fold, sha = choice["selected_fold"], choice["checkpoint_sha256"]
            else:
                fold = common_fold
                sha = next(
                    row["checkpoint_sha256"] for row in choice["folds"] if row["fold"] == fold
                )
            models[role] = _model(output, config, manifest, seed, fold, sha).to(device)
            lineage.update({f"{role}_fold": fold, f"{role}_checkpoint": sha})
        yield common_fold, models, lineage


@torch.inference_mode()
def _predict(runs, sidecars, partition):
    _, features, config, _, _, partitions, _ = runs[0]
    device = torch.device(config.device)
    rows = []
    with ExitStack() as stack:
        clean = stack.enter_context(h5py.File(features, "r"))
        conditions = {
            condition: stack.enter_context(h5py.File(path, "r"))
            for condition, (path, _) in sidecars.items()
        }
        for seed in config.seeds:
            for fold, models, lineage in _checkpoint_pairs(runs, seed, partition, device):
                frame = partitions[seed]["test" if fold is None else f"fold_{fold}_val"]
                for row in frame.itertuples():
                    slide = row.slide_id
                    original = clean[slide]
                    coords = original["coords"][:]
                    bag0 = torch.from_numpy(original["embeddings"][0]).to(device)
                    anchor = {role: _forward(model, bag0, device) for role, model in models.items()}
                    for condition, file in [("clean", None), *conditions.items()]:
                        if file is None:
                            mask = torch.zeros(len(coords), device=device, dtype=torch.bool)
                            bag, predictions = bag0, anchor
                        else:
                            mask = torch.from_numpy(
                                SlidePerturbation(condition, slide, coords).mask
                            ).to(device)
                            bag = torch.from_numpy(file[slide]["embeddings"][:]).to(device)
                            predictions = {
                                role: _forward(model, bag, device) for role, model in models.items()
                            }
                        record = {
                            "seed": seed,
                            "slide_id": slide,
                            "patient_id": row.patient_id,
                            "y_true": int(row.label),
                            "condition": condition,
                            "patches": len(coords),
                            "affected_patches": int(mask.sum().item()),
                            **lineage,
                        }
                        for role, model in models.items():
                            record.update(
                                _forward_fields(
                                    role, predictions[role], anchor[role], mask, bag0, bag, model
                                )
                            )
                        rows.append(record)
            print(f"{partition}: finished seed {seed}", flush=True)
    return pd.DataFrame(rows)


@torch.inference_mode()
def _inspect_cases(output, errors, runs, sidecars, scope, reference_name):
    cfg = runs[0][2]
    selected_cases = []
    for category, row in example_errors(errors):
        with (
            h5py.File(runs[0][1], "r") as clean,
            h5py.File(sidecars[row.condition][0], "r") as side,
        ):
            coords = clean[row.slide_id]["coords"][:]
            original = torch.from_numpy(clean[row.slide_id]["embeddings"][0]).to(cfg.device)
            changed = torch.from_numpy(side[row.slide_id]["embeddings"][:]).to(cfg.device)
        weights = []
        for run, fold, sha in zip(
            runs,
            (row.a_fold, row.candidate_fold),
            (row.a_checkpoint, row.candidate_checkpoint),
            strict=True,
        ):
            model = _model(run[0], run[2], run[3], row.seed, fold, sha)
            weights.append(tuple(model(bag)[2].cpu().numpy()[0] for bag in (original, changed)))
        mask = SlidePerturbation(row.condition, row.slide_id, coords).mask
        filename = f"attention_{category}.png"
        render_attention_case(output / filename, coords, mask, weights, row, scope, reference_name)
        selected_cases.append(
            {
                "category": category,
                "seed": row.seed,
                "slide_id": row.slide_id,
                "condition": row.condition,
                "figure": filename,
            }
        )
    atomic_json(output / "attention_cases.json", selected_cases)


def _write_reports(output, frame, reference, candidate, scope, threshold, resamples, cost):
    metrics = pd.DataFrame(paired_metrics(frame, threshold))
    contrasts = paired_intervals(frame, resamples=resamples)
    atomic_csv(output / "paired_slide_predictions.csv", frame.to_dict("records"))
    atomic_csv(output / "seed_metrics.csv", metrics.to_dict("records"))
    atomic_csv(output / "paired_auroc.csv", contrasts)
    atomic_csv(output / "training_budget.csv", cost)
    macro = (
        metrics.groupby(["condition", "model"], sort=False)
        .mean(numeric_only=True)
        .drop(columns=["seed", "slides", "patients"])
    )
    macro.to_csv(output / "condition_means.csv", float_format="%.8g")
    failures = frame[frame.condition != "clean"].copy()
    for model in ("a", "candidate"):
        correct_clean = (failures[f"{model}_clean"] >= threshold) == failures.y_true
        wrong = (failures[model] >= threshold) != failures.y_true
        failures[f"{model}_degradation_error"] = correct_clean & wrong
    failures = failures[failures.a_degradation_error | failures.candidate_degradation_error].copy()
    failures["max_probability_shift"] = np.maximum(
        abs(failures.a - failures.a_clean), abs(failures.candidate - failures.candidate_clean)
    )
    failures.sort_values(
        ["condition", "max_probability_shift", "seed", "slide_id"],
        ascending=[True, False, True, True],
    ).to_csv(output / "degradation_errors.csv", index=False)
    render_report(output, metrics, contrasts, reference, candidate, scope)

    lines = [
        f"# {candidate} compared with {reference}",
        "",
        scope,
        "",
        "Slide AUROC differences average within-seed contrasts with equal condition weights.",
        "The intervals resample paired patient clusters across the observed held-out predictions.",
        "They are conditional on these fits and the fixed rendering seed.",
        "",
        "| Endpoint | AUROC difference | 95% patient-bootstrap interval |",
        "|---|---:|---:|",
    ]
    for row in contrasts:
        if (
            row["endpoint"] in {"Clean", "All corruptions", "Unseen families"}
            and row["contrast"] == "candidate minus reference"
        ):
            lines.append(
                f"| {row['endpoint']} | {row['estimate']:+.4f} | "
                f"[{row['lower_95']:+.4f}, {row['upper_95']:+.4f}] |"
            )
    lines += [
        "",
        "The per-condition table includes clean-adjusted drop contrasts and exploratory intervals.",
        "The error inventory includes all clean-correct to shifted-wrong transitions.",
        "Attention redistribution is a descriptive output of the model.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return failures


def compare(*, baseline, candidate, cache, output, partition="test", resamples=1000):
    """Reuse the frozen patient protocol and evaluate a complete, common suite."""
    if partition not in {"test", "validation"} or resamples < 1:
        raise ValueError("Choose test or validation and a positive bootstrap count.")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    a, x = runs = [load_frozen_run(directory) for directory in (baseline, candidate)]
    reference_id = a[2].model_id
    if (
        reference_id not in {"AMIL-NoAug", "AMIL-Model-X-AugOnly"}
        or x[2].robustness_weight is None
        or reference_id == x[2].model_id
    ):
        raise ValueError(
            "Compare Model X or its augmentation control with Model A, or X with the control."
        )
    reference_name = "Model A" if reference_id == "AMIL-NoAug" else "Augmentation only"
    reference_config, candidate_config = a[2].to_dict(), x[2].to_dict()
    reference_config.pop("robustness_weight", None)
    candidate_config.pop("robustness_weight")
    if (
        reference_config != candidate_config
        or any(a[3][key] != x[3][key] for key in ("inventory_sha256", "split_hash"))
        or a[6]["sha256"] != x[6]["sha256"]
    ):
        raise ValueError("Runs must match in protocol, clean features, runtime, and partitions.")
    for run in runs:
        source = run[0]
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Comparison outputs must be independent of both training runs.")
    _validate_output(output, a[1])
    sidecars = {}
    for condition in CONDITIONS:
        path = sidecar_path(cache, condition).resolve()
        _validate_output(output, path)
        sidecars[condition] = (path, validate_sidecar(path, a[1], a[6], condition))
    sidecar_hashes = {name: info["sha256"] for name, (_, info) in sidecars.items()}
    for run in runs:
        for condition, expected in run[3]["identity"].get("robustness_sha256", {}).items():
            if sidecar_hashes[condition] != expected:
                raise ValueError(f"{condition}: comparison sidecar differs from training.")
    scope = (
        "TCGA-LUSC frozen cohort"
        if a[3]["verified_reference_cohort"] and len(a[2].seeds) == 5
        else (
            "Verified nonreference protocol"
            if a[6]["official_provenance_verified"]
            else "SYNTHETIC / UNVERIFIED"
        )
    ) + (" • Held-out test" if partition == "test" else " • Development OOF validation")
    identity = {
        "baseline_run": a[3]["fingerprint"],
        "candidate_run": x[3]["fingerprint"],
        "candidate_name": x[2].model_id,
        "reference_name": reference_name,
        "partition": partition,
        "resamples": resamples,
        "scope": scope,
        "sidecar_sha256": sidecar_hashes,
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "comparison.json", identity)
    frame = _predict(runs, sidecars, partition)
    for path, info in [(a[1], a[6]), *sidecars.values()]:
        _assert_feature_stable(path, info, hash_contents=True)
    cost = []
    for run in runs:
        cfg = run[2]
        for choice in run[4]["seeds"]:
            for fold in choice["folds"]:
                steps = math.ceil(fold["train_slides"] / cfg.batch_size) * fold["epochs_run"]
                cost.append(
                    {
                        "model": cfg.model_id,
                        "seed": choice["seed"],
                        "fold": fold["fold"],
                        "selected_epoch": fold["best_epoch"],
                        "epochs_run": fold["epochs_run"],
                        "optimizer_steps": steps,
                        "training_bag_forwards": len(cfg.training_views)
                        * fold["train_slides"]
                        * fold["epochs_run"],
                    }
                )
    errors = _write_reports(
        output, frame, reference_name, x[2].model_id, scope, a[2].threshold, resamples, cost
    )
    _inspect_cases(output, errors, runs, sidecars, scope, reference_name)
    seal_stage(output, run_fingerprint=x[3]["fingerprint"], details=identity)
    return identity
