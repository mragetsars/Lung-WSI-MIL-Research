
"""Uncertainty-based selective prediction with validation-only thresholds."""

import math

import numpy as np

from lung_wsi_mil.evaluation.metrics import (
    binary_metrics,
    validate_predictions,
)

TARGET_COVERAGE = 0.8


def _validate_uncertainty(values):
    values = np.asarray(values, dtype=np.float64)

    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "Uncertainty must be a nonempty finite nonnegative vector."
        )

    return values


def _prepare(labels, probabilities, uncertainty, threshold):
    labels, probabilities = validate_predictions(
        labels, probabilities, threshold
    )
    uncertainty = _validate_uncertainty(uncertainty)

    if uncertainty.shape != labels.shape:
        raise ValueError("Uncertainty must align with predictions.")

    errors = (
        (probabilities >= threshold).astype(np.int64)
        != labels
    ).astype(np.int64)

    return labels, probabilities, uncertainty, errors


def risk_coverage_curve(
    labels,
    probabilities,
    uncertainty,
    *,
    threshold=0.5,
):
    """Keep equal-uncertainty slides together; integrate by coverage increments."""
    _, _, uncertainty, errors = _prepare(
        labels, probabilities, uncertainty, threshold
    )

    order = np.argsort(uncertainty, kind="stable")
    scores = uncertainty[order]
    cumulative_errors = np.cumsum(errors[order])

    endpoints = np.flatnonzero(
        np.r_[scores[1:] != scores[:-1], True]
    )

    points = []
    previous_coverage = 0.0
    aurc = 0.0

    for index in endpoints:
        accepted = int(index + 1)
        incorrect = int(cumulative_errors[index])

        coverage = accepted / len(scores)
        risk = incorrect / accepted

        aurc += (coverage - previous_coverage) * risk

        points.append({
            "uncertainty_threshold": float(scores[index]),
            "accepted": accepted,
            "rejected": len(scores) - accepted,
            "incorrect": incorrect,
            "coverage": coverage,
            "risk": risk,
            "accuracy": 1.0 - risk,
        })

        previous_coverage = coverage

    return {
        "n_slides": len(scores),
        "aurc": float(aurc),
        "full_coverage_risk": points[-1]["risk"],
        "points": points,
        "integration": (
            "Coverage increments weighted by risk at their right endpoint"
        ),
        "tie_policy": "All equal-uncertainty observations accepted together",
        "unit": "one Original view per slide",
    }


def fit_uncertainty_policy(
    validation_uncertainty,
    *,
    target_coverage=TARGET_COVERAGE,
):
    """Fit thresholds using validation uncertainty only."""
    scores = np.sort(
        _validate_uncertainty(validation_uncertainty)
    )

    if (
        isinstance(target_coverage, bool)
        or not math.isfinite(target_coverage)
        or not 0 < target_coverage <= 1
    ):
        raise ValueError("target_coverage must be in (0,1].")

    def boundary(fraction):
        index = math.ceil(fraction * len(scores)) - 1
        return float(scores[index])

    cutoff = boundary(target_coverage)

    return {
        "schema_version": 1,
        "fit_split": "validation",
        "target_coverage": float(target_coverage),
        "validation_n_slides": len(scores),
        "acceptance_threshold": cutoff,
        "validation_achieved_coverage": float(
            (scores <= cutoff).mean()
        ),
        "low_upper": boundary(1 / 3),
        "medium_upper": boundary(2 / 3),
        "acceptance_rule": "uncertainty <= acceptance_threshold",
        "group_rule": (
            "Low <= low_upper; Medium > low_upper and <= medium_upper; "
            "High > medium_upper"
        ),
        "test_used_for_selection": False,
    }


def apply_uncertainty_policy(
    labels,
    probabilities,
    uncertainty,
    policy,
    *,
    threshold=0.5,
):
    """Apply a frozen validation policy to another split."""
    labels, probabilities, uncertainty, errors = _prepare(
        labels, probabilities, uncertainty, threshold
    )

    if (
        policy.get("fit_split") != "validation"
        or policy.get("test_used_for_selection") is not False
    ):
        raise ValueError("A validation-only policy is required.")

    cutoff = policy["acceptance_threshold"]
    low = policy["low_upper"]
    medium = policy["medium_upper"]

    _validate_uncertainty([cutoff, low, medium])

    if low > medium:
        raise ValueError("Uncertainty group boundaries are invalid.")

    accepted = uncertainty <= cutoff

    masks = {
        "low": uncertainty <= low,
        "medium": (uncertainty > low) & (uncertainty <= medium),
        "high": uncertainty > medium,
    }

    def summarize(mask):
        count = int(mask.sum())

        return {
            "count": count,
            "fraction": count / len(labels),
            "incorrect": int(errors[mask].sum()),
            "risk": float(errors[mask].mean()) if count else None,
            "mean_uncertainty": (
                float(uncertainty[mask].mean()) if count else None
            ),
            "metrics": (
                binary_metrics(
                    labels[mask],
                    probabilities[mask],
                    threshold=threshold,
                )
                if count else None
            ),
        }

    return {
        "coverage": float(accepted.mean()),
        "accepted": summarize(accepted),
        "rejected": summarize(~accepted),
        "groups": {
            name: summarize(mask)
            for name, mask in masks.items()
        },
        "policy": policy,
    }


def uncertainty_measures(records):
    """Baseline supports entropy; MC models also support variance."""
    if not records:
        raise ValueError("No prediction records.")

    measures = {
        "entropy": _validate_uncertainty([
            row["predictive_entropy"] for row in records
        ])
    }

    variances = [
        row["predictive_variance"] for row in records
    ]

    available = [value is not None for value in variances]

    if any(available) and not all(available):
        raise ValueError("Partially missing MC variance.")

    if all(available):
        measures["variance"] = _validate_uncertainty(variances)

    return measures
