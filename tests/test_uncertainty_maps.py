import numpy as np
import pytest

from lung_wsi_mil.visualization.uncertainty import (
    export_patch_uncertainty,
    rasterize_uncertainty,
    read_patch_uncertainty,
    render_uncertainty_from_preprocessing,
)
from tests.experiment_fixtures import make_experiment_inputs


def make_record():
    return {
        "slide_id": "slide-001",
        "patient_id": "patient-001",
        "view": "Original",
        "patch_count": 3,
        "mc_samples": 10,
        "probability_tumor": 0.7,
    }


def test_uncertainty_export_and_read_roundtrip(tmp_path):
    coordinates = np.array(
        [[0, 0], [512, 0], [0, 512]],
        dtype=np.int64,
    )
    mean = np.array([0.2, 0.7, 0.9])
    variance = np.array([0.01, 0.08, 0.04])

    path = export_patch_uncertainty(
        tmp_path,
        make_record(),
        coordinates,
        mean,
        variance,
        {"model_id": "AMIL-MC-Dropout"},
    )

    slide, coords, loaded_mean, loaded_variance, samples = (
        read_patch_uncertainty(path)
    )

    assert slide == "slide-001"
    np.testing.assert_array_equal(coords, coordinates)
    np.testing.assert_allclose(loaded_mean, mean)
    np.testing.assert_allclose(loaded_variance, variance)
    assert samples == 10

    assert path.is_file()
    assert path.with_suffix(".json").is_file()


def test_uncertainty_rejects_variance_above_bernoulli_bound(tmp_path):
    coordinates = np.array([[0, 0]], dtype=np.int64)

    with pytest.raises(ValueError, match="variance"):
        export_patch_uncertainty(
            tmp_path,
            {**make_record(), "patch_count": 1},
            coordinates,
            [0.5],
            [0.26],
            {},
        )


def test_uncertainty_rejects_misaligned_patch_arrays(tmp_path):
    coordinates = np.array(
        [[0, 0], [512, 0]],
        dtype=np.int64,
    )

    with pytest.raises(ValueError, match="align"):
        export_patch_uncertainty(
            tmp_path,
            {**make_record(), "patch_count": 2},
            coordinates,
            [0.5],
            [0.01, 0.02],
            {},
        )


def test_uncertainty_detects_modified_export(tmp_path):
    coordinates = np.array([[0, 0]], dtype=np.int64)

    path = export_patch_uncertainty(
        tmp_path,
        {**make_record(), "patch_count": 1},
        coordinates,
        [0.5],
        [0.05],
        {},
    )

    content = path.read_text(encoding="utf-8")
    path.write_text(
        content.replace("0.5", "0.6", 1),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="provenance"):
        read_patch_uncertainty(path)



def test_rasterize_uncertainty_averages_overlaps_and_preserves_unknown_pixels():
    coordinates = np.asarray(
        [[0, 0], [2, 0]],
        dtype=np.int64,
    )

    raw, coverage = rasterize_uncertainty(
        coordinates,
        [0.01, 0.09],
        slide_dimensions=(8, 4),
        patch_size_level0=4,
        size=(8, 4),
    )

    assert raw[0, 0] == pytest.approx(0.01)
    assert raw[0, 2] == pytest.approx(0.05)
    assert raw[0, 5] == pytest.approx(0.09)

    assert coverage[0, 2] == 2
    assert np.isnan(raw[0, 7])
    assert coverage[0, 7] == 0


def test_uncertainty_rasterization_scales_and_clips_slide_edges():
    coordinates = np.asarray(
        [[6, 4]],
        dtype=np.int64,
    )

    raw, coverage = rasterize_uncertainty(
        coordinates,
        [0.12],
        slide_dimensions=(8, 6),
        patch_size_level0=4,
        size=(4, 3),
    )

    assert coverage.sum() == 1
    assert raw[2, 3] == pytest.approx(0.12)
    assert np.isnan(raw[0, 0])


def test_uncertainty_render_uses_source_geometry_and_rejects_misalignment(
    tmp_path,
):
    source = make_experiment_inputs(tmp_path / "source")

    slide = "slide-000-0"

    preprocessing = (
        source["patch_root"]
        / "slides"
        / slide
        / "preprocessing"
    )

    coordinates = np.load(
        preprocessing / "coordinates.npy",
        allow_pickle=False,
    )

    count = len(coordinates)

    record = {
        "slide_id": slide,
        "patient_id": "patient-000",
        "view": "Original",
        "patch_count": count,
        "mc_samples": 10,
    }

    uncertainty_csv = export_patch_uncertainty(
        tmp_path / "uncertainty",
        record,
        coordinates,
        np.full(count, 0.5),
        np.linspace(0.001, 0.20, count),
        {"model_id": "AMIL-MC-Dropout"},
    )

    output = tmp_path / "uncertainty-map"

    metadata = render_uncertainty_from_preprocessing(
        uncertainty_csv,
        preprocessing,
        output,
        max_size=128,
    )

    assert metadata["slide_id"] == slide
    assert metadata["mc_samples"] == 10
    assert metadata["raster_size"] == [128, 64]
    assert metadata["display_vmin"] == 0.0
    assert metadata["display_vmax"] == 0.25
    assert metadata["overlay_generated"]

    assert (output / "uncertainty_raw.npy").is_file()
    assert (output / "coverage.npy").is_file()
    assert (output / "uncertainty_heatmap.png").is_file()
    assert (output / "uncertainty_overlay.png").is_file()
    assert (output / "uncertainty_overview.png").is_file()
    assert (output / "uncertainty_overview.svg").is_file()
    assert (output / "uncertainty_map.json").is_file()

    raw = np.load(
        output / "uncertainty_raw.npy",
        allow_pickle=False,
    )

    coverage = np.load(
        output / "coverage.npy",
        allow_pickle=False,
    )

    assert raw.shape == (64, 128)
    assert coverage.shape == raw.shape
    assert np.isfinite(raw[coverage > 0]).all()
    assert np.isnan(raw[coverage == 0]).all()

    np.save(
        preprocessing / "coordinates.npy",
        coordinates[::-1],
        allow_pickle=False,
    )

    with pytest.raises(ValueError, match="coordinates/order"):
        render_uncertainty_from_preprocessing(
            uncertainty_csv,
            preprocessing,
            tmp_path / "misaligned-map",
            max_size=128,
        )


def test_uncertainty_rejects_impossible_variance_given_mean(tmp_path):
    with pytest.raises(ValueError, match="mean-dependent"):
        export_patch_uncertainty(tmp_path, {**make_record(), "patch_count": 1},
                                 np.array([[0, 0]], dtype=np.int64), [0.9], [0.15], {})
