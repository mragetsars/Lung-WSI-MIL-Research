"""Final research diagnostics; never fit a policy on the held-out test."""

import math
from collections import defaultdict

import numpy as np

from lung_wsi_mil.evaluation.metrics import binary_metrics, validate_predictions
from lung_wsi_mil.evaluation.selective import (
    apply_uncertainty_policy,
    risk_coverage_curve,
    uncertainty_measures,
)

BOOTSTRAP_METRICS = (
    "auroc",
    "average_precision",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "brier_score",
    "ece",
    "top_label_ece",
)


def patient_bootstrap_metrics(records, policies, *, threshold=0.5, resamples=1000, seed=42):
    """Percentile CIs conditional on a frozen model and frozen validation policies."""
    labels, probabilities = validate_predictions(
        [r["y_true"] for r in records], [r["probability_tumor"] for r in records], threshold
    )
    patients = [r["patient_id"] for r in records]
    if any(not isinstance(p, str) or not p.strip() for p in patients):
        raise ValueError("Every slide requires a patient ID.")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 0:
        raise ValueError("resamples must be a nonnegative integer.")
    groups = defaultdict(list)
    for i, patient in enumerate(patients):
        groups[patient].append(i)
    groups = [np.asarray(groups[p], dtype=np.int64) for p in sorted(groups)]
    measures = uncertainty_measures(records)
    if set(measures) != set(policies):
        raise ValueError("Missing or extra validation policies.")
    for policy in policies.values():
        if (
            policy.get("fit_split") != "validation"
            or policy.get("test_used_for_selection") is not False
        ):
            raise ValueError("Bootstrap requires frozen validation policies.")
        cutoff = float(policy["acceptance_threshold"])
        if not math.isfinite(cutoff) or cutoff < 0:
            raise ValueError("Invalid acceptance threshold.")
    names = list(BOOTSTRAP_METRICS)
    for name in measures:
        names.extend((f"aurc_{name}", f"selective_coverage_{name}", f"selective_risk_{name}"))

    def statistic(indices):
        y, p = labels[indices], probabilities[indices]
        metrics = binary_metrics(y, p, threshold=threshold)
        result = {name: metrics[name] for name in BOOTSTRAP_METRICS}
        errors = (p >= threshold) != y
        for name, scores in measures.items():
            u = scores[indices]
            accepted = u <= policies[name]["acceptance_threshold"]
            result[f"aurc_{name}"] = risk_coverage_curve(y, p, u, threshold=threshold)["aurc"]
            result[f"selective_coverage_{name}"] = float(accepted.mean())
            result[f"selective_risk_{name}"] = (
                float(errors[accepted].mean()) if accepted.any() else None
            )
        return result

    point = statistic(np.arange(len(labels)))
    values = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for name, value in statistic(indices).items():
            if value is not None:
                values[name].append(float(value))

    intervals = {}
    for name, samples in values.items():
        interval = (
            np.quantile(samples, [0.025, 0.975]).tolist()
            if point[name] is not None and len(samples) >= 2 and len(groups) >= 2
            else None
        )
        intervals[name] = {
            "estimate": point[name],
            "interval": interval,
            "resamples_valid": len(samples),
            "resamples_undefined": resamples - len(samples),
        }
    auc = intervals["auroc"]
    return {
        "method": "patient-cluster percentile bootstrap",
        "confidence": 0.95,
        "resamples_requested": resamples,
        "resamples_valid": auc["resamples_valid"],
        "single_class_resamples_skipped": resamples - auc["resamples_valid"],
        "patients": len(groups),
        "seed": int(seed),
        "auroc_interval": auc["interval"],
        "reason": None
        if auc["interval"] is not None
        else "Requires at least two patients and two valid resamples with defined AUROC.",
        "intervals": intervals,
        "interpretation": "Conditional on the fitted model and validation policy; not uncertainty from retraining or independent cohorts. Small samples and few valid resamples are unreliable.",
    }


def raw_mc_rows(record, probabilities, elapsed, provenance, split):
    """Serialize every slide-level stochastic probability and cumulative elapsed time."""
    p = np.asarray(probabilities, dtype=np.float64)
    t = np.asarray(elapsed, dtype=np.float64)
    count = record["mc_samples"]
    if count <= 0 or p.shape != (count,) or t.shape != p.shape:
        raise ValueError("Raw MC samples/times must match the configured pass count.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid raw MC probabilities.")
    if not np.isfinite(t).all() or (t < 0).any() or (np.diff(t) < 0).any():
        raise ValueError("Invalid cumulative MC timings.")
    if not np.isclose(p.mean(), record["probability_tumor"], rtol=1e-6, atol=1e-7):
        raise ValueError("MC samples do not reconstruct the recorded mean.")
    if not np.isclose(p.var(), record["predictive_variance"], rtol=1e-5, atol=1e-8):
        raise ValueError("MC samples do not reconstruct the recorded variance.")
    if t[-1] > record["inference_time_seconds"] + 1e-9:
        raise ValueError("MC pass timing exceeds total inference time.")
    if split not in ("validation", "test"):
        raise ValueError("Unknown split.")
    return [
        {
            **provenance,
            "split": split,
            "slide_id": record["slide_id"],
            "patient_id": record["patient_id"],
            "y_true": record["y_true"],
            "view": record["view"],
            "mc_pass": i + 1,
            "mc_samples": count,
            "probability_tumor": float(value),
            "cumulative_pass_seconds": float(t[i]),
        }
        for i, value in enumerate(p)
    ]


def mc_prefix_report(records, raw_rows, *, threshold=0.5):
    """Nested prefixes of a single run, not independent timing benchmarks."""
    if not records or len({r["slide_id"] for r in records}) != len(records):
        raise ValueError("Expected unique nonempty slide predictions.")
    counts = {r["mc_samples"] for r in records}
    if len(counts) != 1 or min(counts) <= 0:
        raise ValueError("A common positive MC pass count is required.")
    total = counts.pop()
    by_slide = defaultdict(list)
    for row in raw_rows:
        by_slide[row["slide_id"]].append(row)
    if set(by_slide) != {r["slide_id"] for r in records}:
        raise ValueError("Raw MC slide coverage mismatch.")
    arrays, times = [], []
    for record in records:
        rows = sorted(by_slide[record["slide_id"]], key=lambda r: r["mc_pass"])
        if [r["mc_pass"] for r in rows] != list(range(1, total + 1)):
            raise ValueError("Missing or duplicate MC pass.")
        if any(
            r["patient_id"] != record["patient_id"]
            or r["y_true"] != record["y_true"]
            or r["mc_samples"] != total
            or r["view"] != record["view"]
            for r in rows
        ):
            raise ValueError("Raw MC provenance mismatch.")
        p = [r["probability_tumor"] for r in rows]
        t = [r["cumulative_pass_seconds"] for r in rows]
        raw_mc_rows(record, p, t, {}, rows[0]["split"])
        arrays.append(p)
        times.append(t)
    samples, times = np.asarray(arrays), np.asarray(times)
    labels = [r["y_true"] for r in records]
    reference = np.asarray([r["probability_tumor"] for r in records])
    reference_var = np.asarray([r["predictive_variance"] for r in records])
    results = []
    for count in sorted({min(5, total), min(10, total), min(20, total), total}):
        p = samples[:, :count].mean(axis=1)
        v = samples[:, :count].var(axis=1)
        if count == total:
            # Preserve the exact float32-based main inference result at the operating T.
            p, v = reference, reference_var
        entropy = np.zeros_like(p)
        mask = (p > 0) & (p < 1)
        entropy[mask] = -p[mask] * np.log(p[mask]) - (1 - p[mask]) * np.log1p(-p[mask])
        if count == total:
            entropy = np.asarray([r["predictive_entropy"] for r in records])
        metrics = binary_metrics(labels, p, threshold=threshold)
        results.append(
            {
                "mc_samples": count,
                "n_slides": len(records),
                **{name: metrics[name] for name in BOOTSTRAP_METRICS},
                "aurc_entropy": risk_coverage_curve(labels, p, entropy, threshold=threshold)[
                    "aurc"
                ],
                "aurc_variance": risk_coverage_curve(labels, p, v, threshold=threshold)["aurc"],
                "mean_variance": float(v.mean()),
                "mean_entropy": float(entropy.mean()),
                "mean_absolute_probability_difference_vs_full": float(np.abs(p - reference).mean()),
                "mean_absolute_variance_difference_vs_full": float(
                    np.abs(v - reference_var).mean()
                ),
                "decision_disagreement_vs_full": float(
                    ((p >= threshold) != (reference >= threshold)).mean()
                ),
                "mean_cumulative_pass_seconds": float(times[:, count - 1].mean()),
            }
        )
    return {
        "reference_mc_samples": total,
        "rows": results,
        "method": "Nested prefixes of the same sampled probabilities; prefix timing excludes final stacking/reduction. Not independent runs.",
        "test_used_for_selection": False,
    }


def runtime_report(records):
    times = np.asarray([r["inference_time_seconds"] for r in records], dtype=np.float64)
    if not len(times) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Invalid inference times.")
    return {
        "n_slides": len(times),
        "mean_seconds": float(times.mean()),
        "median_seconds": float(np.median(times)),
        "total_seconds": float(times.sum()),
        "scope": "Per-slide model evaluation with device synchronization; MC includes sampling and patch diagnostics. Excludes feature extraction, data loading and map rendering. Not an end-to-end benchmark.",
    }


def uncertainty_distribution(records):
    measures = uncertainty_measures(records)
    correct = np.asarray([r["y_true"] == r["y_pred"] for r in records])
    rows = []
    report = {}
    for name, values in measures.items():
        report[name] = {}
        for label, mask in (("correct", correct), ("incorrect", ~correct)):
            selected = values[mask]
            report[name][label] = {
                "count": int(mask.sum()),
                "mean": float(selected.mean()) if len(selected) else None,
                "median": float(np.median(selected)) if len(selected) else None,
            }
        rows.extend(
            {
                "slide_id": r["slide_id"],
                "patient_id": r["patient_id"],
                "correct": bool(ok),
                "measure": name,
                "uncertainty": float(value),
            }
            for r, ok, value in zip(records, correct, values, strict=True)
        )
    return {
        "groups": report,
        "rows": rows,
        "interpretation": "Descriptive slide-level error groups, not clinically validated artifact labels.",
    }


def fit_patch_policy(variances, *, target=0.8):
    """Pooled validation patch variance cutoff; large bags contribute more patches."""
    scores = np.asarray(variances, dtype=np.float64)
    if (
        scores.ndim != 1
        or not len(scores)
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 0.25 + 1e-8)).any()
    ):
        raise ValueError("Invalid validation patch variances.")
    if isinstance(target, bool) or not math.isfinite(target) or not 0 < target <= 1:
        raise ValueError("Invalid target patch retention.")
    cutoff = float(np.sort(scores)[math.ceil(target * len(scores)) - 1])
    return {
        "fit_split": "validation",
        "validation_n_patches": len(scores),
        "target_patch_retention": target,
        "variance_threshold": cutoff,
        "validation_achieved_retention": float((scores <= cutoff).mean()),
        "tie_rule": "Retain all patches with variance <= cutoff; no forced patch if empty.",
        "weighting": "Pooled patches, not equal weighting of slides",
        "test_used_for_selection": False,
    }


def patch_filter_report(rows, deterministic_records, *, threshold=0.5):
    """Compare filtered, random matched-size and full deterministic bags on common slides."""
    full = {r["slide_id"]: r for r in deterministic_records}
    if not rows or len(rows) != len(full) or {r["slide_id"] for r in rows} != set(full):
        raise ValueError("Patch filtering and deterministic slide coverage differ.")
    enriched = []
    for row in rows:
        reference = full[row["slide_id"]]
        if (
            row["patient_id"] != reference["patient_id"]
            or row["y_true"] != reference["y_true"]
            or row["patch_count"] != reference["patch_count"]
        ):
            raise ValueError("Patch filtering provenance differs.")
        enriched.append({**row, "full_deterministic_probability": reference["probability_tumor"]})
    accepted = [r for r in enriched if r["retained_patches"] > 0]
    counts = sum(r["patch_count"] for r in enriched)
    retained = sum(r["retained_patches"] for r in enriched)
    comparisons = {}
    for name, column in (
        ("filtered", "filtered_probability"),
        ("matched_random", "random_probability"),
        ("full_same_slides", "full_deterministic_probability"),
    ):
        comparisons[name] = (
            binary_metrics(
                [r["y_true"] for r in accepted], [r[column] for r in accepted], threshold=threshold
            )
            if accepted
            else None
        )
    comparisons["full_all_slides"] = binary_metrics(
        [r["y_true"] for r in enriched],
        [r["full_deterministic_probability"] for r in enriched],
        threshold=threshold,
    )
    return {
        "n_slides": len(enriched),
        "accepted_slides": len(accepted),
        "slide_coverage": len(accepted) / len(enriched),
        "patch_retention": retained / counts,
        "mean_slide_patch_retention": float(
            np.mean([r["retained_patches"] / r["patch_count"] for r in enriched])
        ),
        "comparisons": comparisons,
        "rows": enriched,
        "interpretation": "Exploratory deterministic re-inference after MC-variance patch filtering; same checkpoint; one seeded matched-size random subset per nonempty slide. Empty bags are referred, not forced into a class. Not clinical validation.",
    }


def inference_comparison(records, deterministic_records, deterministic_policy, *, threshold=0.5):
    """Controlled comparison: only inference mode changes on the identical checkpoint."""
    a = {r["slide_id"]: r for r in records}
    b = {r["slide_id"]: r for r in deterministic_records}
    if not a or len(a) != len(records) or len(b) != len(deterministic_records) or set(a) != set(b):
        raise ValueError("Same-checkpoint comparison requires matched unique slides.")
    for key in a:
        if any(
            a[key][field] != b[key][field]
            for field in ("patient_id", "y_true", "patch_count", "view")
        ):
            raise ValueError("Same-checkpoint comparison has mismatched slide provenance.")
    results = {}
    for mode, rows in (("mc", list(a.values())), ("deterministic", list(b.values()))):
        y = [r["y_true"] for r in rows]
        p = [r["probability_tumor"] for r in rows]
        scores = [r["predictive_entropy"] for r in rows]
        result = {
            "metrics": binary_metrics(y, p, threshold=threshold),
            "runtime": runtime_report(rows),
            "mc_samples": rows[0]["mc_samples"],
            "aurc_entropy": risk_coverage_curve(y, p, scores, threshold=threshold)["aurc"],
        }
        if mode == "deterministic":
            result["selective_entropy"] = apply_uncertainty_policy(
                y, p, scores, deterministic_policy, threshold=threshold
            )
        results[mode] = result
    return {
        "same_checkpoint": True,
        "same_test_slides": True,
        "test_used_for_selection": False,
        "modes": results,
        "interpretation": "Controlled inference-mode contrast; separately trained no-dropout baseline still required for the full model comparison.",
    }
