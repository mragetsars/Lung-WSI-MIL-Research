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
