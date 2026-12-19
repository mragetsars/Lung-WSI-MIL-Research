"""Final diagnostics: arithmetic, isolation, provenance and empty-bag handling."""

import math

import numpy as np
import pytest
import torch

from lung_wsi_mil.evaluation.research import (
    fit_patch_policy,
    inference_comparison,
    mc_prefix_report,
    patch_filter_report,
    patient_bootstrap_metrics,
    raw_mc_rows,
    runtime_report,
    uncertainty_distribution,
)
from lung_wsi_mil.evaluation.selective import fit_uncertainty_policy
from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.mil.evaluation import _filtered_patch_predictions, evaluate_model
from tests.test_training import make_batch


def record(slide, patient, label, p, variance=None, count=0):
    entropy = -(p * math.log(p) + (1 - p) * math.log1p(-p)) if 0 < p < 1 else 0.0
    return {
        "slide_id": slide,
        "patient_id": patient,
        "y_true": label,
        "probability_tumor": p,
        "predictive_variance": variance,
        "predictive_entropy": entropy,
        "mc_samples": count,
        "y_pred": int(p >= 0.5),
        "view": "Original",
        "patch_count": 3,
        "inference_time_seconds": 1.0,
    }


def test_raw_samples_reconstruct_population_statistics_and_prefixes():
    p = np.array([0.1, 0.9] * 5)
    q = np.array([0.7] * 10)
    records = [
        record("a", "A", 0, float(p.mean()), float(p.var()), 10),
        record("b", "B", 1, float(q.mean()), float(q.var()), 10),
    ]
    elapsed = np.linspace(0.01, 0.5, 10)
    rows = raw_mc_rows(records[0], p, elapsed, {"seed": 2}, "test")
    rows += raw_mc_rows(records[1], q, elapsed, {"seed": 2}, "test")
    report = mc_prefix_report(records, rows)
    assert len(rows) == 20
    assert [r["mc_samples"] for r in report["rows"]] == [5, 10]
    assert report["rows"][0]["mean_absolute_probability_difference_vs_full"] == pytest.approx(0.04)
    assert report["rows"][-1]["mean_absolute_probability_difference_vs_full"] == 0
    assert report["rows"][-1]["mean_absolute_variance_difference_vs_full"] == 0
    assert report["rows"][-1]["mean_cumulative_pass_seconds"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        mc_prefix_report(records, rows[:-1])


def test_raw_samples_reject_invalid_summary_or_timing():
    r = record("a", "A", 1, 0.5, 0.09, 2)
    with pytest.raises(ValueError, match="mean"):
        raw_mc_rows(r, [0.1, 0.2], [0.1, 0.2], {}, "validation")
    with pytest.raises(ValueError, match="variance"):
        raw_mc_rows(r, [0.4, 0.6], [0.1, 0.2], {}, "validation")
    with pytest.raises(ValueError, match="timings"):
        raw_mc_rows(r, [0.2, 0.8], [0.2, 0.1], {}, "validation")
    assert len(raw_mc_rows(r, [0.2, 0.8], [0.1, 0.2], {}, "validation")) == 2


def test_bootstrap_preserves_whole_mixed_label_patient_clusters():
    records = [
        record("a", "A", 0, 0.1),
        record("b", "A", 1, 0.9),
        record("c", "B", 0, 0.1),
        record("d", "B", 1, 0.9),
    ]
    policy = {"entropy": fit_uncertainty_policy([0.6])}
    result = patient_bootstrap_metrics(records, policy, resamples=20, seed=7)
    assert result["patients"] == 2
    assert result["resamples_valid"] == 20
    assert result["auroc_interval"] == [1, 1]
    assert result["intervals"]["brier_score"]["interval"] == pytest.approx([0.01, 0.01])
    assert result["intervals"]["selective_coverage_entropy"]["interval"] == [1, 1]
    assert result == patient_bootstrap_metrics(records, policy, resamples=20, seed=7)


def test_bootstrap_reports_undefined_metrics_and_disabled_intervals():
    records = [record("a", "A", 0, 0.1), record("b", "B", 0, 0.2)]
    policy = {"entropy": fit_uncertainty_policy([0.01])}
    result = patient_bootstrap_metrics(records, policy, resamples=10)
    assert result["auroc_interval"] is None
    assert result["intervals"]["auroc"]["resamples_valid"] == 0
    assert result["intervals"]["selective_risk_entropy"]["interval"] is None
    assert result["intervals"]["accuracy"]["interval"] == [1, 1]
    disabled = patient_bootstrap_metrics(records, policy, resamples=0)
    assert all(value["interval"] is None for value in disabled["intervals"].values())
    one_cluster = patient_bootstrap_metrics(records[:1], policy, resamples=10)
    assert one_cluster["intervals"]["accuracy"]["interval"] is None


def test_bootstrap_rejects_nonvalidation_policy():
    policy = fit_uncertainty_policy([0.1])
    policy["fit_split"] = "test"
    with pytest.raises(ValueError, match="frozen validation"):
        patient_bootstrap_metrics([record("a", "A", 0, 0.1)], {"entropy": policy}, resamples=1)


def test_uncertainty_distribution_keeps_empty_error_groups_explicit():
    r = [record("a", "A", 0, 0.1)]
    report = uncertainty_distribution(r)
    assert report["groups"]["entropy"]["correct"]["count"] == 1
    assert report["groups"]["entropy"]["incorrect"]["mean"] is None
    assert len(report["rows"]) == 1
    assert runtime_report(r)["mean_seconds"] == 1.0


def test_patch_policy_uses_pooled_validation_scores_and_preserves_ties():
    policy = fit_patch_policy([0.01, 0.02, 0.02, 0.20], target=0.5)
    assert policy["variance_threshold"] == 0.02
    assert policy["validation_achieved_retention"] == 0.75
    assert policy["fit_split"] == "validation"
    assert not policy["test_used_for_selection"]
    with pytest.raises(ValueError):
        fit_patch_policy([0.26])


def test_patch_filter_handles_empty_bags_without_inventing_predictions():
    model = AMIL(input_dim=2, attention_dim=4, dropout_rate=0.4).eval()
    bag = torch.ones(3, 2)
    scores = np.array([0.01, 0.02, 0.03])
    with torch.inference_mode():
        empty = _filtered_patch_predictions(model, bag, scores, 0, "a")
        full = _filtered_patch_predictions(model, bag, scores, 0.25, "a")
        first = _filtered_patch_predictions(model, bag, scores, 0.02, "a")
        second = _filtered_patch_predictions(model, bag, scores, 0.02, "a")
    assert empty["retained_patches"] == 0 and empty["filtered_probability"] is None
    assert full["retained_patches"] == 3
    assert full["filtered_probability"] == full["random_probability"]
    assert first == second and first["retained_patches"] == 2
    rows = [{"slide_id": "a", "patient_id": "A", "y_true": 1, "patch_count": 3, **empty}]
    result = patch_filter_report(rows, [record("a", "A", 1, 0.8)])
    assert result["slide_coverage"] == 0
    assert result["comparisons"]["filtered"] is None
    assert result["comparisons"]["full_all_slides"]["accuracy"] == 1


def test_same_checkpoint_comparison_refuses_mismatched_labels():
    mc = [record("a", "A", 1, 0.8, 0.01, 10)]
    deterministic = [record("a", "A", 1, 0.4)]
    policy = fit_uncertainty_policy([0.7])
    result = inference_comparison(mc, deterministic, policy)
    assert result["same_checkpoint"]
    assert result["modes"]["mc"]["metrics"]["accuracy"] == 1
    assert result["modes"]["deterministic"]["metrics"]["accuracy"] == 0
    with pytest.raises(ValueError, match="provenance"):
        inference_comparison(mc, [record("a", "A", 0, 0.4)], policy)


def test_evaluation_raw_callback_and_filter_preserve_model_state():
    torch.manual_seed(33)
    model = AMIL(input_dim=2, attention_dim=4, dropout_rate=0.4)
    model.train()
    model.attention_hidden[0].eval()
    modes = [module.training for module in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    batch = make_batch([torch.randn(7, 2)], [1])
    samples = []
    result = evaluate_model(
        model,
        [batch],
        mc_samples=5,
        patch_filter_threshold=0.25,
        mc_samples_callback=lambda *args: samples.append(args),
    )
    r, probabilities, times = samples[0]
    assert len(raw_mc_rows(r, probabilities, times, {}, "test")) == 5
    assert result["patch_filter_predictions"][0]["retained_patches"] == 7
    assert [module.training for module in model.modules()] == modes
    assert all(torch.equal(value, state[k]) for k, value in model.state_dict().items())
    assert evaluate_model(model, [batch])["patch_filter_predictions"] == []
    with pytest.raises(ValueError, match="requires MC"):
        evaluate_model(model, [batch], patch_filter_threshold=0.1)
