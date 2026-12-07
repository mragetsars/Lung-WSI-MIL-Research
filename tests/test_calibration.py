"""Independent calibration arithmetic and input validation."""

import numpy as np
import pytest

from lung_wsi_mil.evaluation.metrics import (
    binary_metrics,
    calibration_report,
    summarize_seed_metrics,
)


def test_calibration_matches_manual_arithmetic():
    labels = [0, 1, 1, 0]
    probabilities = [0.1, 0.2, 0.9, 1.0]

    report = calibration_report(labels, probabilities)

    assert report["brier_score"] == pytest.approx(0.415)
    assert report["ece"] == pytest.approx(0.45)

    assert sum(
        row["count"] for row in report["bins"]
    ) == 4

    assert sum(
        row["ece_contribution"] for row in report["bins"]
    ) == pytest.approx(report["ece"])


def test_tumor_probability_and_top_label_ece_are_distinct():
    report = calibration_report([0, 0], [0.2, 0.8])

    assert report["ece"] == pytest.approx(0.5)
    assert report["top_label_ece"] == pytest.approx(0.3)


def test_perfectly_calibrated_groups_have_zero_ece():
    labels = [0, 0, 0, 1, 0, 1, 1, 1]
    probabilities = [0.25] * 4 + [0.75] * 4

    report = calibration_report(labels, probabilities)

    assert report["ece"] == pytest.approx(0)
    assert report["top_label_ece"] == pytest.approx(0)


def test_bin_boundaries_and_empty_bins():
    report = calibration_report(
        [0, 0, 1, 1, 1],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        n_bins=4,
    )

    assert [
        row["count"] for row in report["bins"]
    ] == [1, 1, 1, 2]

    empty_report = calibration_report(
        [0, 1], [0.5, 0.5]
    )

    empty_bins = [
        row for row in empty_report["bins"]
        if row["count"] == 0
    ]

    assert len(empty_bins) == 9

    for row in empty_bins:
        assert row["mean_score"] is None
        assert row["observed_rate"] is None
        assert row["ece_contribution"] == 0


@pytest.mark.parametrize(
    "n_bins", [0, -1, True, 1.5]
)
def test_invalid_bin_counts_are_rejected(n_bins):
    with pytest.raises(ValueError, match="n_bins"):
        calibration_report(
            [0, 1], [0.2, 0.8], n_bins=n_bins
        )


@pytest.mark.parametrize(
    "labels,probabilities",
    [
        ([], []),
        ([0], [np.nan]),
        ([2], [0.5]),
        ([0], [1.01]),
    ],
)
def test_invalid_calibration_inputs_are_rejected(
    labels, probabilities
):
    with pytest.raises(ValueError):
        calibration_report(labels, probabilities)


def test_single_class_calibration_remains_defined():
    report = calibration_report([0, 0], [0.1, 0.2])

    assert report["ece"] == pytest.approx(0.15)
    assert report["brier_score"] == pytest.approx(0.025)


def test_calibration_is_integrated_into_binary_and_seed_metrics():
    first = binary_metrics([0, 1], [0.2, 0.8])
    second = binary_metrics([0, 1], [0.4, 0.6])

    assert first["ece"] == pytest.approx(0.2)
    assert second["ece"] == pytest.approx(0.4)

    aggregate = summarize_seed_metrics([first, second])

    assert aggregate["metrics"]["ece"]["mean"] == pytest.approx(0.3)
    assert aggregate["metrics"]["ece"]["defined_seeds"] == 2

    assert aggregate["metrics"]["top_label_ece"]["mean"] == pytest.approx(0.3)
