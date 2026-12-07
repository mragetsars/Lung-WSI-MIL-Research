
"""Selective prediction arithmetic, ties, and validation isolation."""

import numpy as np
import pytest

from lung_wsi_mil.evaluation.selective import (
    apply_uncertainty_policy,
    fit_uncertainty_policy,
    risk_coverage_curve,
    uncertainty_measures,
)


def test_risk_coverage_arithmetic():
    result = risk_coverage_curve(
        [0, 1, 1, 0],
        [0.1, 0.2, 0.8, 0.9],
        [0.1, 0.2, 0.3, 0.4],
    )

    assert result["aurc"] == pytest.approx(1 / 3)

    assert [
        row["coverage"] for row in result["points"]
    ] == pytest.approx([0.25, 0.5, 0.75, 1.0])

    assert [
        row["risk"] for row in result["points"]
    ] == pytest.approx([0, 0.5, 1 / 3, 0.5])

    assert result["full_coverage_risk"] == pytest.approx(0.5)


def test_tied_uncertainties_are_order_independent():
    first = risk_coverage_curve(
        [0, 1, 1],
        [0.1, 0.2, 0.9],
        [0.1, 0.1, 0.2],
    )

    second = risk_coverage_curve(
        [1, 0, 1],
        [0.2, 0.1, 0.9],
        [0.1, 0.1, 0.2],
    )

    assert first == second
    assert len(first["points"]) == 2

    assert first["points"][0]["coverage"] == pytest.approx(2 / 3)


def test_perfect_predictions_have_zero_risk():
    result = risk_coverage_curve(
        [0, 1],
        [0.1, 0.9],
        [0.1, 0.2],
    )
    assert result["aurc"] == 0


def test_fully_incorrect_predictions_have_unit_risk():
    result = risk_coverage_curve(
        [0, 1],
        [0.9, 0.1],
        [0.1, 0.2],
    )
    assert result["aurc"] == 1


def test_policy_thresholds_use_validation_only():
    policy = fit_uncertainty_policy(
        [0.1, 0.2, 0.3, 0.4, 0.5]
    )

    assert policy["acceptance_threshold"] == pytest.approx(0.4)
    assert policy["low_upper"] == pytest.approx(0.2)
    assert policy["medium_upper"] == pytest.approx(0.4)
    assert policy["validation_achieved_coverage"] == pytest.approx(0.8)

    result = apply_uncertainty_policy(
        [0, 1, 1, 0],
        [0.1, 0.9, 0.8, 0.9],
        [0.1, 0.3, 0.5, 0.6],
        policy,
    )

    assert result["coverage"] == pytest.approx(0.5)
    assert result["accepted"]["risk"] == 0
    assert result["rejected"]["risk"] == pytest.approx(0.5)

    assert [
        result["groups"][name]["count"]
        for name in ("low", "medium", "high")
    ] == [1, 1, 2]

    assert policy["acceptance_threshold"] == pytest.approx(0.4)


def test_policy_ties_may_raise_achieved_coverage():
    policy = fit_uncertainty_policy(
        [0.1, 0.1, 0.1, 0.1]
    )

    assert policy["validation_achieved_coverage"] == 1.0

    result = apply_uncertainty_policy(
        [0, 1],
        [0.1, 0.9],
        [0.2, 0.3],
        policy,
    )

    assert result["coverage"] == 0
    assert result["accepted"]["risk"] is None
    assert result["accepted"]["metrics"] is None


def test_reject_policy_not_fitted_on_validation():
    policy = fit_uncertainty_policy([0.1, 0.2])
    policy["fit_split"] = "test"

    with pytest.raises(ValueError, match="validation-only"):
        apply_uncertainty_policy(
            [0, 1], [0.1, 0.9], [0.1, 0.2], policy
        )


@pytest.mark.parametrize(
    "values",
    [[], [np.nan], [np.inf], [-0.1], [[0.1]]],
)
def test_invalid_uncertainty_is_rejected(values):
    with pytest.raises(ValueError):
        fit_uncertainty_policy(values)


def test_uncertainty_length_must_match_predictions():
    with pytest.raises(ValueError, match="align"):
        risk_coverage_curve(
            [0, 1], [0.1, 0.9], [0.1]
        )


@pytest.mark.parametrize("coverage", [0, -0.5, 1.1, True, np.nan])
def test_invalid_target_coverage(coverage):
    with pytest.raises(ValueError):
        fit_uncertainty_policy(
            [0.1, 0.2],
            target_coverage=coverage,
        )


def test_baseline_and_mc_uncertainty_measures():
    baseline = [{
        "predictive_entropy": 0.2,
        "predictive_variance": None,
    }]

    assert set(uncertainty_measures(baseline)) == {"entropy"}

    mc = [{
        "predictive_entropy": 0.2,
        "predictive_variance": 0.03,
    }]

    assert set(uncertainty_measures(mc)) == {
        "entropy", "variance"
    }

    with pytest.raises(ValueError, match="Partially missing"):
        uncertainty_measures(baseline + mc)
