"""Model X routing, paired statistics and frozen-run interoperability."""

import hashlib
import json
from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from lung_wsi_mil.experiments.artifacts import fingerprint, hash_file, verify_stage
from lung_wsi_mil.experiments.config import ExperimentConfig
from lung_wsi_mil.experiments.pipeline import train_experiment
from lung_wsi_mil.experiments.synthetic import make_synthetic_inputs
from lung_wsi_mil.robustness.analysis import _weighted_auc
from lung_wsi_mil.robustness.cache import FORMAT_VERSION, sidecar_path, validate_sidecar
from lung_wsi_mil.robustness.conditions import CONDITIONS, TRAIN_CONDITIONS, SlidePerturbation
from lung_wsi_mil.robustness.evaluate import compare
from lung_wsi_mil.robustness.training import paired_probability_penalty


def test_pixel_conditions_are_deterministic_and_defocus_mask_is_fixed():
    coords = np.array([[512 * i, 0] for i in range(10)])
    rgb = np.random.default_rng(42).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    for condition in CONDITIONS:
        transform = SlidePerturbation(condition, "slide", coords)
        index = np.flatnonzero(transform.mask)[0]
        rendered = transform.apply(rgb, int(index))
        np.testing.assert_array_equal(
            rendered, SlidePerturbation(condition, "slide", coords).apply(rgb, int(index))
        )
        assert rendered.shape == rgb.shape and rendered.dtype == rgb.dtype
        assert np.any(rendered != rgb)
    masks = [SlidePerturbation(f"defocus-{n}", "slide", coords).mask for n in (1, 2, 3)]
    assert int(masks[0].sum()) == 4
    np.testing.assert_array_equal(masks[0], masks[2])
    outside = np.flatnonzero(~masks[0])[0]
    np.testing.assert_array_equal(
        SlidePerturbation("defocus-3", "slide", coords).apply(rgb, outside), rgb
    )


def test_paired_loss_detaches_clean_teacher_and_rejects_misalignment():
    probabilities = torch.tensor([0.3, 0.1, 0.7], requires_grad=True)
    mask = torch.tensor([False, True, True])
    loss = paired_probability_penalty(probabilities, ["slide"] * 3, mask)
    assert loss.item() == pytest.approx(0.10)
    loss.backward()
    torch.testing.assert_close(probabilities.grad, torch.tensor([0.0, -0.2, 0.4]))
    with pytest.raises(ValueError, match="one slide"):
        paired_probability_penalty(probabilities, ["slide", "other", "slide"], mask)


def test_weighted_auc_counts_ties_and_patient_weights():
    y = np.array([0, 1, 1, 0])
    score = np.array([0.2, 0.8, 0.2, 0.7])
    weights = np.array([[2, 2, 1, 4], [1, 1, 3, 3]])
    expected = [roc_auc_score(y, score, sample_weight=w) for w in weights]
    np.testing.assert_allclose(_weighted_auc(y, score, weights), expected)


def _fake_sidecars(directory, features):
    directory.mkdir()
    with h5py.File(features, "r") as clean:
        for index, condition in enumerate(CONDITIONS):
            with h5py.File(sidecar_path(directory, condition), "x") as file:
                identity = {
                    "version": FORMAT_VERSION,
                    "condition": condition,
                    "clean_sha256": hash_file(features),
                }
                file.attrs["identity"] = json.dumps(identity)
                file.attrs["fingerprint"] = fingerprint(identity)
                for slide, reference in clean.items():
                    group = file.create_group(slide)
                    coords = reference["coords"][:]
                    data = reference["embeddings"][0]
                    rng = np.random.default_rng(index + 42)
                    mask = SlidePerturbation(condition, slide, coords).mask
                    data[mask] += rng.normal(0, 0.015 * (index + 1), data[mask].shape).astype(
                        np.float32
                    )
                    group.create_dataset("embeddings", data=data)
                    group.attrs["coords_sha256"] = hashlib.sha256(coords.tobytes()).hexdigest()
                    group.attrs["embeddings_sha256"] = hashlib.sha256(data.tobytes()).hexdigest()


def test_frozen_runs_compare_every_view_and_reject_changed_bytes(tmp_path):
    inputs = make_synthetic_inputs(tmp_path / "inputs")
    sidecars = tmp_path / "cache"
    _fake_sidecars(sidecars, inputs["features"])
    base = ExperimentConfig(
        epochs=1,
        attention_dim=8,
        allow_unverified_features=True,
        augmentation_enabled=False,
    )
    kwargs = {key: inputs[key] for key in ("features", "inventory", "splits")}
    baseline, candidate = tmp_path / "a", tmp_path / "x"
    train_experiment(**kwargs, config=base, output=baseline)
    enhanced = replace(base, robustness_weight=1)
    fit = train_experiment(**kwargs, config=enhanced, output=candidate, robustness_cache=sidecars)
    assert fit["completed_fits"] == 25 and fit["test_forward_passes"] == 0
    assert train_experiment(**kwargs, output=candidate, resume=True) == fit
    for partition in ("test", "validation"):
        report = tmp_path / partition
        result = compare(
            baseline=baseline,
            candidate=candidate,
            cache=sidecars,
            output=report,
            partition=partition,
            resamples=13,
        )
        assert "SYNTHETIC / UNVERIFIED" in result["scope"]
        verify_stage(report, run_fingerprint=result["candidate_run"])
        frame = pd.read_csv(report / "paired_slide_predictions.csv")
        assert set(frame.condition) == {"clean", *CONDITIONS}
        assert frame.groupby(["seed", "slide_id"]).size().eq(13).all()
        assert frame.loc[frame.condition == "clean", "a_attention_tv"].eq(0).all()
        assert frame.loc[frame.condition == "clean", "candidate_feature_shift"].eq(0).all()
        assert frame.loc[frame.condition == "clean", "candidate_attention_shift"].eq(0).all()
        test = pd.read_csv(inputs["splits"] / "seed_2" / "test.csv")
        assert set(frame.loc[frame.seed == 2, "patient_id"]).isdisjoint(test.patient_id) == (
            partition == "validation"
        )
    control = tmp_path / "augmentation-only"
    train_experiment(
        **kwargs,
        config=replace(base, seeds=(2,), robustness_weight=0),
        output=control,
        robustness_cache=sidecars,
    )
    with pytest.raises(ValueError, match="must match"):
        compare(
            baseline=control, candidate=candidate, cache=sidecars, output=tmp_path / "mismatched"
        )
    path = sidecar_path(sidecars, TRAIN_CONDITIONS[0])
    with h5py.File(path, "r+") as modified:
        modified["slide-000-0/embeddings"][0, 0] += 1
    with pytest.raises(ValueError, match="checksum"):
        validate_sidecar(
            path,
            inputs["features"],
            {"sha256": hash_file(inputs["features"]), "official_provenance_verified": False},
            TRAIN_CONDITIONS[0],
        )
