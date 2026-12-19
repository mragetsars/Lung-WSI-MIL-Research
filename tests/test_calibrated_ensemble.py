"""Calibration, dropout and uncertainty decomposition checks."""

import numpy as np
import pandas as pd
import pytest
import torch

from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.workflows.calibrated_ensemble import (
    calibrate,
    decompose,
    entropy,
    fit_calibrator,
    fit_oof,
    sample,
)


def test_calibration_preserves_order_and_handles_extremes():
    p = np.array([0.0, 0.01, 0.1, 0.4, 0.6, 0.8, 0.99, 1.0])
    y = np.array([0, 1, 0, 1, 0, 1, 1, 1])
    coefficients = fit_calibrator(p, y)
    q = calibrate(p, coefficients)
    assert np.isfinite(entropy(q)).all() and np.all(np.diff(q) > 0)
    assert ((q - y) ** 2).mean() < ((p - y) ** 2).mean()
    for bad in ([1, 1], [0, np.nan], [-1, 0]):
        with pytest.raises(ValueError):
            fit_calibrator(bad, [0, 1] if bad != [1, 1] else [0, 0])


def test_vectorized_passes_preserve_inference_mode_and_patch_alignment():
    torch.manual_seed(8)
    bag = torch.randn(5, 8)
    model = AMIL(input_dim=8, attention_dim=3, dropout_rate=0.25).eval()
    det, draws, attention, patch = sample(model, bag, 30)
    assert det == model(bag)[0].item()
    assert all(not layer.training for layer in model.modules())
    assert draws.std() > 0 and patch.shape == (30, 5)
    np.testing.assert_allclose(attention.sum(axis=1), 1.0, atol=1e-6)
    reconstructed = (attention * np.log(patch / (1 - patch))).sum(axis=1)
    np.testing.assert_allclose(draws, 1 / (1 + np.exp(-reconstructed)), atol=1e-6)


def test_total_variance_equals_population_variance():
    for shape in ((5, 30), (5, 30, 17)):
        draws = np.random.default_rng(42).random(shape)
        within, between = decompose(draws)
        np.testing.assert_allclose(within + between, draws.var(axis=(0, 1)))


def test_cross_fit_rejects_overlapping_patients():
    val = pd.DataFrame({"slide_id": ["a", "b"], "patient_id": ["p", "q"], "label": [0, 1]})
    frames = {"train_cv": val, "fold_1_val": val, "test": pd.DataFrame({"patient_id": ["q"]})}
    features = {s: {"embeddings": np.ones((1, 2, 4), dtype=np.float32)} for s in ("a", "b")}
    with pytest.raises(ValueError, match="exclude test patients"):
        fit_oof(
            [AMIL(input_dim=4)],
            frames,
            features,
            type("Cfg", (), {"device": "cpu", "mc_samples": 3}),
            2,
        )


def test_scoring_uses_calibrated_mean_and_frozen_entropy_cutoffs(tmp_path):
    from types import SimpleNamespace

    from lung_wsi_mil.workflows.calibrated_ensemble import evaluate

    torch.manual_seed(32)
    members = [AMIL(input_dim=4, dropout_rate=0.25).eval() for _ in range(5)]
    frame = pd.DataFrame({"slide_id": ["s"], "patient_id": ["p"], "label": [1]})
    features = {"s": {"embeddings": torch.randn(1, 3, 4).numpy(), "coords": np.zeros((3, 2))}}
    cfg = SimpleNamespace(device="cpu", mc_samples=30)
    rules = {"0.7": {"acceptance_threshold": 0.0}, "0.9": {"acceptance_threshold": 1.0}}
    policy = {"coefficients": [1.25, 0.1], "policies": rules}
    scores = evaluate(members, frame, features, cfg, 2, policy, tmp_path / "patches")
    with np.load(tmp_path / "passes.npz") as raw:
        assert raw["draws"].shape == (1, 5, 30)
        expected = calibrate(raw["draws"].mean(), policy["coefficients"])
    row = scores.iloc[0]
    assert set(row.index) == {
        "seed",
        "slide_id",
        "patient_id",
        "y_true",
        "y",
        "entropy",
        "within",
        "between",
        "variance",
        "disagreement",
        "elapsed_ms",
        "patches",
        "y_accept_0.7",
        "y_accept_0.9",
    }
    assert row["y"] == pytest.approx(expected)
    assert row["entropy"] == pytest.approx(entropy(expected))
    assert not row["y_accept_0.7"]
    assert row["y_accept_0.9"]
