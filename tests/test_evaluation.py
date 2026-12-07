"""Independent metric arithmetic and inference isolation checks."""

import copy
import math

import numpy as np
import pytest
import torch

from lung_wsi_mil.data.mil_collate import mil_collate_fn
from lung_wsi_mil.evaluation.metrics import (
    binary_metrics,
    patient_bootstrap_auc,
    prediction_curves,
    summarize_seed_metrics,
)
from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.mil.evaluation import evaluate_model, mc_dropout_predict
from tests.test_training import make_batch


def test_metrics_match_known_rank_and_confusion_arithmetic():
    report = binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert report["auroc"] == pytest.approx(0.75)
    assert report["average_precision"] == pytest.approx(5 / 6)
    assert report["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}
    assert report["accuracy"] == pytest.approx(0.75)
    assert report["sensitivity"] == pytest.approx(0.5)
    assert report["specificity"] == pytest.approx(1)
    assert report["f1"] == pytest.approx(2 / 3)
    assert binary_metrics([0, 1], [0.5, 0.5])["confusion_matrix"]["fp"] == 1


def test_single_class_and_no_positive_predictions_are_explicitly_undefined():
    report = binary_metrics([0, 0], [0.1, 0.2])
    assert report["auroc"] is None
    assert report["sensitivity"] is None
    assert report["precision"] is None
    assert "auroc" in report["undefined_metrics"]
    assert prediction_curves([0, 0], [0.1, 0.2])["roc"] is None


@pytest.mark.parametrize(
    "labels,probabilities",
    [([], []), ([0], [float("nan")]), ([2], [0.2]), ([0], [1.01]), ([0, 1], [0.2])],
)
def test_invalid_metric_inputs_are_rejected(labels, probabilities):
    with pytest.raises(ValueError):
        binary_metrics(labels, probabilities)


def test_bootstrap_keeps_a_mixed_label_patients_slides_together():
    result = patient_bootstrap_auc([0, 1], [0.1, 0.9], ["same", "same"], resamples=30, seed=7)
    assert result["resamples_valid"] == 30
    assert result["single_class_resamples_skipped"] == 0
    assert result["auroc_interval"] == [1.0, 1.0]
    assert result == patient_bootstrap_auc(
        [0, 1], [0.1, 0.9], ["same", "same"], resamples=30, seed=7
    )


def test_repeated_seed_summary_does_not_pool_repeated_observations():
    reports = [binary_metrics([0, 1], [0.1, 0.9]), binary_metrics([0, 1], [0.9, 0.1])]
    summary = summarize_seed_metrics(reports)
    assert summary["metrics"]["auroc"]["mean"] == 0.5
    assert summary["metrics"]["auroc"]["sample_std"] == pytest.approx(2**-0.5)
    assert summary["pooled_test_auc"] is None


def _sample(slide, label, count):
    return (
        torch.ones(3, count, 2),
        torch.zeros(count, 2, dtype=torch.long),
        torch.tensor(float(label)),
        slide,
        "patient-" + slide,
    )


def test_original_only_collate_retains_one_bag_and_aligned_metadata_per_slide():
    batch = mil_collate_fn([_sample("a", 0, 2), _sample("b", 1, 1)], view_indices=(0,))
    assert batch[0].shape == (2, 2, 2)
    assert batch[3] == ["a", "b"]
    assert batch[5].tolist() == [False, False]
    assert torch.isneginf(batch[0][1, 1]).all()
    assert (batch[1][1, 1] == -1).all()



def test_mc_dropout_returns_stochastic_samples_and_restores_eval_state():
    torch.manual_seed(123)
    model = AMIL(input_dim=2, attention_dim=16, dropout_rate=0.5)
    model.eval()
    before = copy.deepcopy(model.state_dict())

    linear = model.attention_hidden[0]
    dropout = model.attention_hidden[2]
    patch_dropout = model.patch_dropout
    observed_states = []

    def capture_mode(module, inputs, output):
        observed_states.append(
            (
                model.training,
                linear.training,
                dropout.training,
                patch_dropout.training,
                torch.is_grad_enabled(),
            )
        )

    handle = linear.register_forward_hook(capture_mode)
    try:
        result = mc_dropout_predict(model, torch.randn(32, 2), num_samples=30)
    finally:
        handle.remove()

    assert result["probability_samples"].shape == (30,)
    assert result["prediction_samples"].shape == (30,)
    assert result["attention_samples"].shape == (30, 32)
    assert result["mean_attention"].shape == (32,)

    assert result["patch_probability_samples"].shape == (30, 32)
    assert result["mean_patch_probability"].shape == (32,)
    assert result["variance_patch_probability"].shape == (32,)

    assert torch.isfinite(result["patch_probability_samples"]).all()
    assert torch.isfinite(result["mean_patch_probability"]).all()
    assert torch.isfinite(result["variance_patch_probability"]).all()

    assert (
        (result["patch_probability_samples"] >= 0)
        & (result["patch_probability_samples"] <= 1)
    ).all()

    assert (result["variance_patch_probability"] >= 0).all()
    assert torch.any(result["variance_patch_probability"] > 0)
    assert result["num_samples"] == 30
    assert result["inference_time_seconds"] >= 0

    p = result["mean_probability"]
    expected_entropy = (
        0.0 if p in (0.0, 1.0)
        else -(p * math.log(p) + (1.0 - p) * math.log1p(-p))
    )
    assert result["predictive_entropy"] == pytest.approx(expected_entropy)
    assert 0.0 <= result["predictive_entropy"] <= math.log(2)

    assert result["variance_probability"] == pytest.approx(
        result["probability_samples"].var(unbiased=False).item()
    )
    assert result["mean_probability"] == pytest.approx(
        result["probability_samples"].mean().item()
    )
    torch.testing.assert_close(
        result["mean_attention"],
        result["attention_samples"].mean(dim=0),
    )
    torch.testing.assert_close(
        result["attention_samples"].sum(dim=1),
        torch.ones(30),
        rtol=1e-5,
        atol=1e-6,
    )

    assert len(observed_states) == 30
    assert all(
        state == (False, False, True, True, False)
        for state in observed_states
    )

    torch.testing.assert_close(
        result["mean_patch_probability"],
        result["patch_probability_samples"].mean(dim=0),
    )

    torch.testing.assert_close(
        result["variance_patch_probability"],
        result["patch_probability_samples"].var(
            dim=0,
            unbiased=False,
        ),
    )
    assert model.training is False
    assert all(
        torch.equal(before[key], value)
        for key, value in model.state_dict().items()
    )


def test_mc_dropout_restores_original_training_mode():
    model = AMIL(input_dim=2, attention_dim=4, dropout_rate=0.5)
    model.train()
    original_states = [module.training for module in model.modules()]

    mc_dropout_predict(model, torch.randn(8, 2), num_samples=3)

    assert [module.training for module in model.modules()] == original_states


@pytest.mark.parametrize("num_samples", [0, -1, 1.5, True])
def test_mc_dropout_rejects_invalid_sample_counts(num_samples):
    model = AMIL(input_dim=2, attention_dim=4, dropout_rate=0.5)
    with pytest.raises(ValueError, match="num_samples"):
        mc_dropout_predict(model, torch.randn(8, 2), num_samples=num_samples)


def test_mc_dropout_rejects_models_without_active_dropout():
    model = AMIL(input_dim=2, attention_dim=4, dropout_rate=0.0)
    with pytest.raises(ValueError, match="Dropout layer"):
        mc_dropout_predict(model, torch.randn(8, 2), num_samples=3)


def test_evaluation_preserves_parameters_and_training_mode_and_exports_attention():
    torch.manual_seed(7)
    model = AMIL(input_dim=2, attention_dim=3)
    before = copy.deepcopy(model.state_dict())
    batch = make_batch([torch.ones(2, 2), -torch.ones(1, 2)], [1, 0])
    exported = []
    result = evaluate_model(model, [batch], attention_callback=lambda *args: exported.append(args))
    assert model.training
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    assert result["num_slides"] == 2
    assert [item[1].shape for item in exported] == [(2, 2), (1, 2)]
    assert all(np.isclose(item[2].sum(), 1) for item in exported)
    assert all(record["view"] == "Original" for record in result["predictions"])


def test_evaluation_exports_patch_uncertainty_to_callback():
    torch.manual_seed(31)

    model = AMIL(
        input_dim=2,
        attention_dim=8,
        dropout_rate=0.5,
    )

    batch = make_batch([torch.randn(7, 2)], [1])
    exported = []

    result = evaluate_model(
        model,
        [batch],
        mc_samples=8,
        patch_uncertainty_callback=lambda *args: exported.append(args),
    )

    assert len(exported) == 1

    record, coordinates, mean_probability, variance = exported[0]

    assert record["slide_id"] == "slide-0"
    assert record["patch_count"] == 7

    assert coordinates.shape == (7, 2)
    assert mean_probability.shape == (7,)
    assert variance.shape == (7,)

    assert np.isfinite(mean_probability).all()
    assert np.isfinite(variance).all()

    assert ((mean_probability >= 0) & (mean_probability <= 1)).all()
    assert (variance >= 0).all()

    assert result["predictions"][0]["mc_samples"] == 8


def test_patch_uncertainty_callback_is_not_called_without_mc():
    model = AMIL(input_dim=2, attention_dim=4, dropout_rate=0.0)
    batch = make_batch([torch.randn(5, 2)], [0])
    exported = []

    evaluate_model(
        model,
        [batch],
        patch_uncertainty_callback=lambda *args: exported.append(args),
    )

    assert exported == []


def test_evaluation_rejects_augmentation_and_misaligned_padding():
    model = AMIL(input_dim=2, attention_dim=3)
    batch = list(make_batch([torch.ones(2, 2), torch.ones(1, 2)], [1, 0]))
    batch[5][0] = True
    with pytest.raises(ValueError, match="Original-only"):
        evaluate_model(model, [batch])
    batch[5][0] = False
    batch[1][1, 1] = 0
    with pytest.raises(ValueError, match="align exactly"):
        evaluate_model(model, [batch])
    assert model.training
