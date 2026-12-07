"""Real optimizer/checkpoint paths on synthetic data, including an interrupted epoch."""

import json
from dataclasses import replace

import pandas as pd
import pytest
import torch

from lung_wsi_mil.experiments import fold as fold_module
from lung_wsi_mil.experiments.artifacts import fingerprint, hash_file, load_checkpoint, read_json
from lung_wsi_mil.experiments.config import ExperimentConfig
from lung_wsi_mil.experiments.fold import fit_fold
from lung_wsi_mil.experiments.inputs import load_metadata, validate_partitions
from lung_wsi_mil.experiments.pipeline import evaluate_experiment, train_experiment
from lung_wsi_mil.experiments.reproducibility import configure_runtime
from tests.experiment_fixtures import make_experiment_inputs


def _config(**kwargs):
    return ExperimentConfig(
        epochs=1,
        patience=2,
        attention_dim=4,
        batch_size=4,
        bootstrap_resamples=10,
        heatmap_limit=1,
        heatmap_max_size=128,
        allow_unverified_features=True,
        **kwargs,
    )


@pytest.mark.parametrize("augmentation_enabled", [True, False], ids=["augmented", "noaug"])
def test_complete_25_fit_workflow_selects_before_test_and_exports_spatial_maps(
    tmp_path, monkeypatch, augmentation_enabled
):
    inputs = make_experiment_inputs(tmp_path / "inputs")
    output = tmp_path / "experiment"
    config = _config(augmentation_enabled=augmentation_enabled)
    expected_model = "AMIL" if augmentation_enabled else "AMIL-NoAug"
    expected_views = ["Original", "Aug1", "Aug2"] if augmentation_enabled else ["Original"]
    trained = train_experiment(
        features=inputs["features"],
        inventory=inputs["inventory"],
        splits=inputs["splits"],
        output=output,
        config=config,
    )
    assert trained["completed_fits"] == 25
    assert trained["test_forward_passes"] == 0
    assert not (output / "test").exists()
    assert len(list((output / "training").glob("seed_*/fold_*/best.pt"))) == 25
    assert (
        read_json(output / "run.json")["identity"]["protocol"]["training_views"] == expected_views
    )
    for path in (output / "training").glob("seed_*/fold_*/history.json"):
        for epoch in read_json(path):
            assert epoch["train_bags"] == len(expected_views) * epoch["train_slides"]
    for selection in trained["seeds"]:
        seed = selection["seed"]
        oof = pd.read_csv(output / f"training/seed_{seed}/validation_oof_predictions.csv")
        test = pd.read_csv(inputs["splits"] / f"seed_{seed}/test.csv")
        assert not set(oof.patient_id) & set(test.patient_id)
        assert not set(oof.slide_id) & set(test.slide_id)
        assert not oof.slide_id.duplicated().any()
        assert set(oof.model_id) == {expected_model}

    def forbidden_training(*args, **kwargs):
        raise AssertionError("Final test must never optimize a model.")

    monkeypatch.setattr(fold_module, "train_one_epoch", forbidden_training)
    result = evaluate_experiment(output=output, patch_root=inputs["patch_root"])
    assert result["completed_test_seeds"] == 5
    assert result["completed_training_fits"] == 25
    assert result["attention_slides"] == 20
    assert result["heatmaps"] == 5
    assert result["input_scope"] == "SYNTHETIC_OR_UNVERIFIED"
    assert not result["verified_reference_cohort"]
    assert result["aggregate"]["pooled_test_auc"] is None
    assert len(list((output / "test").glob("seed_*/heatmaps/*/overlay.png"))) == 5
    assert len(list((output / "test").glob("seed_*/attention/*.csv"))) == 20
    for selection, tested in zip(trained["seeds"], result["seeds"], strict=True):
        assert selection["selected_fold"] == tested["selected_fold"]
        assert selection["checkpoint_sha256"] == tested["checkpoint_sha256"]
        assert tested["metrics"]["n_slides"] == 4
        assert tested["metrics"]["n_patients"] == 2
        assert not tested["test_used_for_selection"]
        predictions = pd.read_csv(output / f"test/seed_{selection['seed']}/predictions.csv")
        assert set(predictions.view) == {"Original"}
        assert set(predictions.model_id) == {expected_model}
        assert set(predictions.seed) == {selection["seed"]}
        assert set(predictions.fold) == {selection["selected_fold"]}
        assert set(predictions.checkpoint_sha256) == {selection["checkpoint_sha256"]}
        assert (predictions.patch_count > 0).all()
        assert predictions.probability_tumor.between(0, 1).all()

        _assert_selective_artifacts(
            output / f"test/seed_{selection['seed']}",
            predictions,
            expected_measures={"entropy"},
        )

        _assert_calibration_artifacts(
            output / f"test/seed_{selection['seed']}",
            predictions,
        )
        assert predictions.y_pred.equals((predictions.probability_tumor >= 0.5).astype(int))
    with pytest.raises(FileExistsError, match="Final-test output exists"):
        evaluate_experiment(output=output, patch_root=inputs["patch_root"])
    import lung_wsi_mil.mil.evaluation as evaluation

    monkeypatch.setattr(
        evaluation,
        "evaluate_model",
        lambda *a, **kw: pytest.fail("Cached test must not forward again."),
    )
    assert (
        evaluate_experiment(output=output, patch_root=inputs["patch_root"], resume=True) == result
    )


def test_interrupted_fold_resume_matches_uninterrupted_model_and_history(tmp_path, monkeypatch):
    inputs = make_experiment_inputs(tmp_path / "inputs")
    config = replace(_config(seeds=(2,)), epochs=3)
    configure_runtime(config)
    frames, hashes = validate_partitions(
        load_metadata(inputs["inventory"]), inputs["splits"], config
    )
    context = {
        "fingerprint": "a" * 64,
        "config_hash": fingerprint(config.to_dict()),
        "inventory_sha256": hash_file(inputs["inventory"]),
        "split_hash": fingerprint(hashes),
        "features": {"sha256": hash_file(inputs["features"])},
    }
    kwargs = {
        "features": inputs["features"],
        "train_frame": frames[2]["fold_1_train"],
        "val_frame": frames[2]["fold_1_val"],
        "config": config,
        "context": context,
        "seed": 2,
        "fold": 1,
    }
    baseline = fit_fold(directory=tmp_path / "baseline", **kwargs)
    original = fold_module.train_one_epoch
    calls = 0

    def interrupted(*args, **kw):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption after an atomic epoch")
        return original(*args, **kw)

    monkeypatch.setattr(fold_module, "train_one_epoch", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        fit_fold(directory=tmp_path / "resumed", **kwargs)
    assert (tmp_path / "resumed/last.pt").is_file()
    assert not (tmp_path / "resumed/complete.json").exists()
    monkeypatch.setattr(fold_module, "train_one_epoch", original)
    resumed = fit_fold(directory=tmp_path / "resumed", **kwargs)
    assert baseline["validation"] == resumed["validation"]
    assert read_json(tmp_path / "baseline/history.json") == read_json(
        tmp_path / "resumed/history.json"
    )
    states = [
        load_checkpoint(tmp_path / name / "best.pt", run_fingerprint="a" * 64, seed=2, fold=1)
        for name in ("baseline", "resumed")
    ]
    assert all(
        torch.equal(states[0]["model_state"][key], states[1]["model_state"][key])
        for key in states[0]["model_state"]
    )


def test_resume_rejects_changed_protocol_and_corrupt_completed_checkpoints(tmp_path):
    inputs = make_experiment_inputs(tmp_path / "inputs")
    config = _config(seeds=(2,))
    kwargs = {
        "features": inputs["features"],
        "inventory": inputs["inventory"],
        "splits": inputs["splits"],
        "output": tmp_path / "experiment",
    }
    train_experiment(config=config, **kwargs)
    with pytest.raises(FileExistsError, match="Output already exists"):
        train_experiment(config=replace(config, augmentation_enabled=False), **kwargs)
    with pytest.raises(ValueError, match="Resume refused"):
        train_experiment(config=replace(config, epochs=2), resume=True, **kwargs)
    with pytest.raises(ValueError, match="Resume refused"):
        train_experiment(config=replace(config, augmentation_enabled=False), resume=True, **kwargs)
    manifest_path = kwargs["output"] / "run.json"
    original_manifest = manifest_path.read_text()
    changed = json.loads(original_manifest)
    changed["features"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="input references differ"):
        evaluate_experiment(output=kwargs["output"])
    manifest_path.write_text(original_manifest)
    checkpoint = kwargs["output"] / "training/seed_2/fold_1/best.pt"
    with checkpoint.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="corrupt"):
        train_experiment(config=config, resume=True, **kwargs)


def test_invalid_cache_creates_no_experiment_or_fake_results(tmp_path):
    inputs = make_experiment_inputs(tmp_path / "inputs")
    output = tmp_path / "should-not-exist"
    with pytest.raises(ValueError, match="provenance"):
        train_experiment(
            features=inputs["features"],
            inventory=inputs["inventory"],
            splits=inputs["splits"],
            output=output,
            config=replace(_config(), allow_unverified_features=False),
        )
    assert not output.exists()


def test_nonzero_dropout_rate_is_used_for_training_and_final_evaluation(
    tmp_path, monkeypatch
):
    inputs = make_experiment_inputs(tmp_path / "inputs")
    output = tmp_path / "experiment"
    config = replace(
        _config(
            seeds=(2,),
            augmentation_enabled=False,
            dropout_rate=0.25,
        ),
        heatmap_limit=10,
    )

    import lung_wsi_mil.mil.amil as amil_module

    original_amil = amil_module.AMIL
    observed_rates = []

    class RecordingAMIL(original_amil):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            observed_rates.append(self.dropout_rate)

    monkeypatch.setattr(amil_module, "AMIL", RecordingAMIL)
    monkeypatch.setattr(fold_module, "AMIL", RecordingAMIL)

    train_experiment(
        features=inputs["features"],
        inventory=inputs["inventory"],
        splits=inputs["splits"],
        output=output,
        config=config,
    )

    assert observed_rates == [0.25] * 5

    observed_rates.clear()

    evaluated = evaluate_experiment(
        output=output,
        patch_root=inputs["patch_root"],
    )

    assert observed_rates == [0.25]

    predictions = pd.read_csv(output / "test/seed_2/predictions.csv")
    assert set(predictions["model_id"]) == {"AMIL-NoAug-MC-Dropout"}

    uncertainty_dir = output / "test/seed_2/patch_uncertainty"
    csv_paths = sorted(uncertainty_dir.glob("*.csv"))
    json_paths = sorted(uncertainty_dir.glob("*.json"))

    assert len(csv_paths) == len(predictions)
    assert len(json_paths) == len(predictions)

    from lung_wsi_mil.visualization.uncertainty import read_patch_uncertainty

    for csv_path in csv_paths:
        slide_id, coordinates, mean, variance, samples = (
            read_patch_uncertainty(csv_path)
        )

        assert slide_id in set(predictions["slide_id"])
        assert coordinates.ndim == 2
        assert coordinates.shape[1] == 2
        assert len(coordinates) > 0
        assert mean.shape == variance.shape == (len(coordinates),)
        assert samples == config.mc_samples
        assert ((mean >= 0) & (mean <= 1)).all()
        assert (variance >= 0).all()
        assert (variance <= 0.25 + 1e-8).all()

    tested_summary = read_json(output / "test/seed_2/summary.json")

    assert tested_summary["patch_uncertainty_slides"] == len(predictions)

    _assert_selective_artifacts(
        output / "test/seed_2",
        predictions,
        expected_measures={"entropy", "variance"},
    )

    _assert_calibration_artifacts(
        output / "test/seed_2", predictions
    )
    assert tested_summary["uncertainty_maps"] == len(predictions)
    assert evaluated["uncertainty_maps"] == len(predictions)

    overlay_paths = list(
        (output / "test/seed_2/uncertainty_maps").glob(
            "*/uncertainty_overlay.png"
        )
    )
    assert len(overlay_paths) == len(predictions)

    for overlay_path in overlay_paths:
        assert overlay_path.is_file()
        assert (overlay_path.parent / "uncertainty_heatmap.png").is_file()
        assert (overlay_path.parent / "uncertainty_map.json").is_file()
        assert (overlay_path.parent / "uncertainty_raw.npy").is_file()
        assert (overlay_path.parent / "coverage.npy").is_file()



def _assert_calibration_artifacts(directory, predictions):
    report = read_json(directory / "calibration.json")
    metrics = read_json(directory / "metrics.json")

    assert report["n_slides"] == len(predictions)
    assert report["n_bins"] == 10
    assert not report["calibration_fitted"]

    expected_brier = (
        (predictions["probability_tumor"] - predictions["y_true"]) ** 2
    ).mean()

    assert report["brier_score"] == pytest.approx(expected_brier)

    for name in ("brier_score", "ece", "top_label_ece"):
        assert report[name] == pytest.approx(metrics[name])
        assert 0 <= report[name] <= 1

    bins = pd.read_csv(directory / "calibration_bins.csv")

    assert len(bins) == 10
    assert bins["count"].sum() == len(predictions)
    assert bins["ece_contribution"].sum() == pytest.approx(report["ece"])

    top_bins = pd.read_csv(
        directory / "top_label_calibration_bins.csv"
    )

    assert top_bins["count"].sum() == len(predictions)

    assert top_bins["ece_contribution"].sum() == pytest.approx(
        report["top_label_ece"]
    )

    assert (directory / "reliability_diagram.png").is_file()
    assert (directory / "reliability_diagram.svg").is_file()



def _assert_selective_artifacts(
    directory, predictions, *, expected_measures
):
    from lung_wsi_mil.evaluation.selective import (
        fit_uncertainty_policy,
    )

    policy_document = read_json(
        directory / "uncertainty_policy.json"
    )

    validation_path = directory / "uncertainty_validation.csv"

    validation = pd.read_csv(validation_path)

    assert policy_document["fit_split"] == "validation"
    assert not policy_document["test_used_for_selection"]

    assert policy_document["validation_predictions_sha256"] == (
        hash_file(validation_path)
    )

    assert not set(validation.patient_id) & set(predictions.patient_id)
    assert not set(validation.slide_id) & set(predictions.slide_id)

    assert set(validation.checkpoint_sha256) == set(
        predictions.checkpoint_sha256
    )

    assert set(validation.mc_samples) == set(predictions.mc_samples)
    assert set(validation.view) == {"Original"}

    reports = read_json(
        directory / "selective_prediction.json"
    )

    assert set(reports) == expected_measures

    columns = {
        "entropy": "predictive_entropy",
        "variance": "predictive_variance",
    }

    for name in expected_measures:
        policy = policy_document["policies"][name]

        expected = fit_uncertainty_policy(
            validation[columns[name]].to_numpy()
        )

        for field in (
            "acceptance_threshold",
            "low_upper",
            "medium_upper",
        ):
            assert policy[field] == pytest.approx(expected[field])

        report = reports[name]
        curve = report["curve"]

        assert 0 <= curve["aurc"] <= 1

        assert curve["points"][-1]["coverage"] == 1

        full_risk = (
            predictions.y_pred != predictions.y_true
        ).mean()

        assert curve["full_coverage_risk"] == pytest.approx(full_risk)

        result = report["validation_policy_on_test"]

        expected_coverage = (
            predictions[columns[name]] <= policy["acceptance_threshold"]
        ).mean()

        assert result["coverage"] == pytest.approx(expected_coverage)

        assert sum(
            group["count"]
            for group in result["groups"].values()
        ) == len(predictions)

        for extension in ("csv", "png", "svg"):
            assert (
                directory / f"risk_coverage_{name}.{extension}"
            ).is_file()
