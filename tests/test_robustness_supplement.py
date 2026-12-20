"""Audit the robustness supplement without access to TCGA pixels or checkpoints."""

import hashlib
import json
import xml.etree.ElementTree as ET
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scripts import audit_robustness as audit
from scripts.new_shifts import transform
from scripts.plot_robustness import REPORT, render
from sklearn.metrics import roc_auc_score


def test_paired_concordance_with_ties_and_repeated_patients():
    y = np.array([0, 1, 1, 0, 0, 1])
    p = np.array([0.6, 0.6, 0.1, 0.3, 0.2, 0.9])
    w = np.array([[1] * 6, [0, 0, 3, 2, 2, 1], [2, 2, 1, 0, 0, 3]], dtype=np.float32)
    expected = [roc_auc_score(y, p, sample_weight=v) for v in w]
    np.testing.assert_allclose(audit.weighted_auc(y, p, w), expected)
    with pytest.raises(ValueError, match="Single-class"):
        audit.weighted_auc(y, p, y[None, :])


def test_transforms_are_independent_and_horizontal():
    images = np.full((2, 15, 15, 3), 128, np.uint8)
    images[1] = 0
    images[1, 7, 7] = 255
    dark, impulse, flat, blur = transform(images)
    assert np.all(dark == 91)
    np.testing.assert_array_equal(impulse, images[1])
    np.testing.assert_array_equal(flat, images[0])
    expected = np.zeros_like(blur)
    expected[7, 3:12] = 28
    np.testing.assert_array_equal(blur, expected)


def test_holdout_epochs_and_checkpoints():
    keys = ["omitted", "seed", "fold"]
    fits = pd.read_csv(REPORT / "fits.csv").set_index(keys, verify_integrity=True)
    records = pd.read_csv(REPORT / "epochs.csv")
    assert set(fits.index) == set(
        product(["jpeg", "stain", "defocus"], [2, 3, 5, 7, 11], range(1, 6))
    )
    assert fits.epochs.sum() == len(records) == 1807
    for key, g in records.groupby(keys):
        fit = fits.loc[key]
        assert list(g.epoch) == list(range(1, fit.epochs + 1))
        best = g.sort_values(["val_auc", "val_loss", "epoch"], ascending=[False, True, True]).iloc[
            0
        ]
        assert best.epoch == fit.best_epoch and fit.epochs == min(fit.best_epoch + 10, 100)
        assert best.val_auc == pytest.approx(fit.val_auc)
        assert best.val_loss == pytest.approx(fit.val_loss)


def test_means_and_paired_differences():
    df = pd.read_csv(REPORT / "splits.csv")
    assert len(df) == 735 and not df.duplicated(["seed", "arm", "condition"]).any()
    assert set(df.seed) == {2, 3, 5, 7, 11}
    for cond, g in df.groupby("condition"):
        expected = ["a", "x"] if cond in audit.EXTRA else audit.BASE + audit.SINGLE + audit.OMIT
        assert set(g.arm) == set(expected) and len(g) == 5 * len(expected)
        assert g[g.arm == "a"].n.sum() == 699
    draws = {k: np.repeat(g.auc.mean(), 2) for k, g in df.groupby(["condition", "arm"])}
    m, c = audit.summaries(df, draws, audit.BASE + audit.SINGLE + audit.OMIT)
    actual = pd.read_csv(REPORT / "contrasts.csv")
    assert len(actual) == 210 and (actual.lo <= actual.hi).all()
    pd.testing.assert_frame_equal(m, pd.read_csv(REPORT / "means.csv"), atol=1e-10, rtol=0)
    cols = ["scope", "left", "right", "metric", "estimate"]
    pd.testing.assert_frame_equal(c[cols], actual[cols], atol=1e-10, rtol=0)
    primary = actual.query("scope=='all' and left=='x' and right=='a' and metric=='drop_reduction'")
    assert primary.iloc[0].estimate == pytest.approx(0.024385, abs=1e-6)
    assert primary.iloc[0].lo > 0


def test_error_counts_match_existing_examples():
    d = pd.read_csv(REPORT / "errors.csv")
    assert len(d) == 140 and not d.duplicated(["seed", "condition", "y_true"]).any()
    assert (d.groupby("condition").n.sum() == 699).all()
    assert (d.groupby("condition").clean_both_correct.sum() == 646).all()
    assert (d.iloc[:, -4:].sum(axis=1) == d.clean_both_correct).all()
    paired = pd.read_csv(REPORT.parents[1] / "examples/paired.csv")
    orig = d[~d.condition.isin(audit.EXTRA)].groupby(["seed", "condition"], as_index=False).sum()
    pd.testing.assert_frame_equal(orig[paired.columns], paired)


def test_release_integrity():
    assert (REPORT / "effects.svg").read_text() == render()
    ET.fromstring(render())
    prov = json.loads((REPORT / "provenance.json").read_text())
    for name, digest in prov["sha256"].items():
        assert hashlib.sha256((REPORT / name).read_bytes()).hexdigest() == digest
    for n in ("splits", "contrasts", "means", "errors", "fits", "epochs"):
        assert not {"slide_id", "patient_id"}.intersection(
            pd.read_csv(REPORT / (n + ".csv")).columns
        )
