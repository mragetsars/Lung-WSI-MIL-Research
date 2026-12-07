"""Patch-level MC Dropout uncertainty export and validation."""

import csv
import math
import os
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from PIL import Image

from lung_wsi_mil.experiments.artifacts import (
    atomic_csv,
    atomic_json,
    hash_file,
    read_json,
)
from lung_wsi_mil.visualization.figures import MUTED, save_figure, style_axis


def _validate_patch_uncertainty(coordinates, mean_probability, variance):
    coordinates = np.asarray(coordinates)
    mean_probability = np.asarray(mean_probability, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)

    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or not len(coordinates)
        or not np.issubdtype(coordinates.dtype, np.integer)
        or (coordinates < 0).any()
    ):
        raise ValueError(
            "Coordinates must be nonempty nonnegative integer [N,2]."
        )

    count = len(coordinates)

    if mean_probability.shape != (count,) or variance.shape != (count,):
        raise ValueError(
            "Patch probabilities and variance must align with coordinates."
        )

    if (
        not np.isfinite(mean_probability).all()
        or (mean_probability < 0).any()
        or (mean_probability > 1).any()
    ):
        raise ValueError(
            "Mean patch probabilities must be finite and in [0,1]."
        )

    if (
        not np.isfinite(variance).all()
        or (variance < 0).any()
        or (variance > 0.25 + 1e-8).any()
    ):
        raise ValueError(
            "Patch probability variance must be finite and in [0,0.25]."
        )

    if (variance > mean_probability * (1.0 - mean_probability) + 1e-7).any():
        raise ValueError("Patch variance exceeds its mean-dependent Bernoulli bound.")

    return coordinates, mean_probability, variance


def export_patch_uncertainty(
    directory,
    record,
    coordinates,
    mean_probability,
    variance,
    provenance,
):
    """Export one Original-only slide's patch uncertainty with provenance."""

    coordinates, mean_probability, variance = _validate_patch_uncertainty(
        coordinates, mean_probability, variance
    )

    slide_id = record["slide_id"]

    if (
        not isinstance(slide_id, str)
        or not slide_id
        or any(character in slide_id for character in "/\\")
        or slide_id in {".", ".."}
    ):
        raise ValueError("slide_id must be a safe single path component.")

    if record.get("view") != "Original":
        raise ValueError("Patch uncertainty export requires Original-only data.")

    mc_samples = record.get("mc_samples")

    if (
        isinstance(mc_samples, bool)
        or not isinstance(mc_samples, int)
        or mc_samples <= 0
    ):
        raise ValueError("A positive MC sample count is required.")

    if record.get("patch_count") != len(coordinates):
        raise ValueError(
            "Patch count does not match uncertainty coordinates."
        )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / f"{slide_id}.csv"

    rows = [
        {
            "slide_id": slide_id,
            "patient_id": record["patient_id"],
            "view": "Original",
            "patch_index": index,
            "x_level0": int(x),
            "y_level0": int(y),
            "mean_patch_probability": float(mean),
            "variance_patch_probability": float(var),
            "mc_samples": mc_samples,
        }
        for index, ((x, y), mean, var) in enumerate(
            zip(coordinates, mean_probability, variance, strict=True)
        )
    ]

    atomic_csv(path, rows)

    atomic_json(
        path.with_suffix(".json"),
        {
            "schema_version": 1,
            "prediction": record,
            "provenance": provenance,
            "patch_uncertainty_csv_sha256": hash_file(path),
            "patches": len(rows),
            "mc_samples": mc_samples,
            "uncertainty_measure": (
                "Population variance of patch-level predicted probabilities "
                "across MC Dropout samples."
            ),
            "interpretation": (
                "Patch-level MC Dropout uncertainty proxy; "
                "not a tumor segmentation or clinical diagnosis."
            ),
        },
    )

    return path


def read_patch_uncertainty(path):
    """Read and validate an exported patch uncertainty CSV."""

    path = Path(path)

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError("Patch uncertainty CSV is empty.")

    slide_ids = {row["slide_id"] for row in rows}

    if len(slide_ids) != 1 or any(
        row["view"] != "Original" for row in rows
    ):
        raise ValueError("One Original-only slide is required.")

    indices = [int(row["patch_index"]) for row in rows]

    if indices != list(range(len(rows))):
        raise ValueError(
            "Patch indices must be contiguous and preserve source order."
        )

    sample_counts = {int(row["mc_samples"]) for row in rows}

    if len(sample_counts) != 1 or next(iter(sample_counts)) <= 0:
        raise ValueError(
            "MC sample counts must be consistent and positive."
        )

    coordinates = np.asarray(
        [
            [int(row["x_level0"]), int(row["y_level0"])]
            for row in rows
        ],
        dtype=np.int64,
    )

    mean_probability = np.asarray(
        [float(row["mean_patch_probability"]) for row in rows]
    )

    variance = np.asarray(
        [float(row["variance_patch_probability"]) for row in rows]
    )

    coordinates, mean_probability, variance = _validate_patch_uncertainty(
        coordinates, mean_probability, variance
    )

    metadata_path = path.with_suffix(".json")

    if metadata_path.is_file():
        metadata = read_json(metadata_path)

        if metadata.get("patch_uncertainty_csv_sha256") != hash_file(path):
            raise ValueError(
                "Patch uncertainty CSV differs from its exported provenance."
            )

    return (
        next(iter(slide_ids)),
        coordinates,
        mean_probability,
        variance,
        next(iter(sample_counts)),
    )


def rasterize_uncertainty(
    coordinates,
    variance,
    *,
    slide_dimensions,
    patch_size_level0,
    size,
):
    """Area-rasterize patch variance with overlap averaging.

    Unobserved pixels remain NaN. No smoothing or extrapolation is applied.
    Dimensions and patch footprint must come from source preprocessing.
    """
    coordinates = np.asarray(coordinates)
    variance = np.asarray(variance, dtype=np.float64)

    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 2
        or not len(coordinates)
        or not np.issubdtype(coordinates.dtype, np.integer)
    ):
        raise ValueError("Coordinates must be a nonempty integer [N,2] array.")

    _, _, variance = _validate_patch_uncertainty(
        coordinates,
        np.full(len(coordinates), 0.5, dtype=np.float64),
        variance,
    )

    if (
        len(slide_dimensions) != 2
        or len(size) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value <= 0
            for value in (*slide_dimensions, *size)
        )
    ):
        raise ValueError(
            "Slide/output dimensions must be positive integer width/height pairs."
        )

    if (
        isinstance(patch_size_level0, bool)
        or not isinstance(patch_size_level0, (int, float, np.integer, np.floating))
        or not math.isfinite(patch_size_level0)
        or patch_size_level0 <= 0
    ):
        raise ValueError("Level-0 patch footprint must be finite and positive.")

    width, height = map(int, slide_dimensions)
    output_width, output_height = map(int, size)

    if (
        (coordinates[:, 0] >= width).any()
        or (coordinates[:, 1] >= height).any()
    ):
        raise ValueError("A patch origin lies outside the full-slide geometry.")

    scale = np.asarray(
        [output_width / width, output_height / height]
    )

    start = np.floor(coordinates * scale).astype(np.int64)

    stop = np.ceil(
        (coordinates + patch_size_level0) * scale
    ).astype(np.int64)

    stop = np.minimum(
        np.maximum(stop, start + 1),
        [output_width, output_height],
    )

    x0, y0 = start[:, 0], start[:, 1]
    x1, y1 = stop[:, 0], stop[:, 1]

    coverage_diff = np.zeros(
        (output_height + 1, output_width + 1),
        dtype=np.int64,
    )

    variance_diff = np.zeros(
        (output_height + 1, output_width + 1),
        dtype=np.float64,
    )

    rectangles = (
        (x0, y0, 1),
        (x1, y0, -1),
        (x0, y1, -1),
        (x1, y1, 1),
    )

    for xs, ys, sign in rectangles:
        np.add.at(coverage_diff, (ys, xs), sign)
        np.add.at(variance_diff, (ys, xs), sign * variance)

    coverage = coverage_diff.cumsum(0).cumsum(1)[:-1, :-1]
    totals = variance_diff.cumsum(0).cumsum(1)[:-1, :-1]

    uncertainty_map = np.divide(
        totals,
        coverage,
        out=np.full_like(totals, np.nan),
        where=coverage > 0,
    )

    return uncertainty_map, coverage


def _save_uncertainty_numpy(path, values):
    """Atomically save a numeric uncertainty map."""
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")

    try:
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def render_uncertainty_from_preprocessing(
    uncertainty_csv,
    preprocessing,
    output,
    *,
    max_size=1024,
    alpha=0.45,
    title=None,
):
    """Render a patch-aligned MC uncertainty map using source WSI geometry."""

    if (
        isinstance(max_size, bool)
        or not isinstance(max_size, int)
        or not 1 <= max_size <= 4096
    ):
        raise ValueError("max_size must be an integer in [1,4096].")

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not 0 <= alpha <= 1
    ):
        raise ValueError("alpha must be finite and in [0,1].")

    uncertainty_csv, preprocessing, output = map(
        Path,
        (uncertainty_csv, preprocessing, output),
    )

    slide, coordinates, mean_probability, variance, mc_samples = (
        read_patch_uncertainty(uncertainty_csv)
    )

    payload = read_json(preprocessing / "result.json")

    if payload.get("status") != "success":
        raise ValueError("A successful preprocessing result is required.")

    result = payload["result"]
    dimensions = tuple(result["slide_info"]["dimensions"])

    if len(dimensions) != 2 or any(
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        for value in dimensions
    ):
        raise ValueError("Preprocessing slide dimensions must be positive integers.")

    footprint = result["resolution"]["level0_patch_size"]

    source_coordinates = np.load(
        preprocessing / "coordinates.npy",
        allow_pickle=False,
    )

    if (
        source_coordinates.dtype != np.dtype("int64")
        or not np.array_equal(source_coordinates, coordinates)
        or result["valid_patch_count"] != len(variance)
    ):
        raise ValueError(
            "Uncertainty coordinates/order differ from preprocessing source."
        )

    scale = min(1.0, max_size / max(dimensions))

    size = tuple(
        max(1, int(round(value * scale)))
        for value in dimensions
    )

    thumbnail = None
    thumbnail_path = None

    qc = payload.get("files", {}).get("qc")

    if qc and qc.get("thumbnail"):
        thumbnail_path = (
            preprocessing / qc["thumbnail"]
        ).resolve()

        if (
            not thumbnail_path.is_relative_to(preprocessing.resolve())
            or not thumbnail_path.is_file()
        ):
            raise ValueError(
                "Recorded preprocessing thumbnail is unavailable "
                "or outside its source folder."
            )

        with Image.open(thumbnail_path) as image:
            expected_ratio = dimensions[0] / dimensions[1]

            if abs(
                image.width - image.height * expected_ratio
            ) > max(2, image.width * 0.01):
                raise ValueError(
                    "Thumbnail aspect ratio conflicts with full-slide geometry."
                )

            thumbnail = image.convert("RGB").resize(
                size,
                Image.Resampling.LANCZOS,
            )

    raw, coverage = rasterize_uncertainty(
        coordinates,
        variance,
        slide_dimensions=dimensions,
        patch_size_level0=footprint,
        size=size,
    )

    output.mkdir(parents=True, exist_ok=True)

    _save_uncertainty_numpy(
        output / "uncertainty_raw.npy",
        raw.astype(np.float32),
    )

    _save_uncertainty_numpy(
        output / "coverage.npy",
        coverage.astype(np.uint32),
    )

    # Fixed scale across slides: variance in [0, 0.25].
    normalized = np.clip(
        np.nan_to_num(raw, nan=0.0) / 0.25,
        0.0,
        1.0,
    )

    rgba = (
        colormaps["magma"](normalized) * 255
    ).round().astype(np.uint8)

    observed = coverage > 0

    rgba[:, :, 3] = np.where(
        observed,
        255,
        0,
    ).astype(np.uint8)

    Image.fromarray(rgba).save(
        output / "uncertainty_heatmap.png"
    )

    Image.fromarray(
        observed.astype(np.uint8) * 255
    ).save(output / "coverage.png")

    overlay = None

    if thumbnail is not None:
        layer = rgba.copy()

        layer[:, :, 3] = np.where(
            observed,
            int(round(alpha * 255)),
            0,
        ).astype(np.uint8)

        overlay = Image.alpha_composite(
            thumbnail.convert("RGBA"),
            Image.fromarray(layer),
        ).convert("RGB")

        overlay.save(output / "uncertainty_overlay.png")

    figure = Figure(
        figsize=(12 if thumbnail else 8, 4.1),
        layout="constrained",
    )

    axes = np.atleast_1d(
        figure.subplots(1, 3 if thumbnail else 2)
    )

    extent = (
        0,
        dimensions[0],
        dimensions[1],
        0,
    )

    if thumbnail is not None:
        axes[0].imshow(thumbnail, extent=extent)
        axes[0].set_title("Source thumbnail")

        axes[1].imshow(rgba, extent=extent)
        axes[1].set_title("Patch uncertainty")

        axes[2].imshow(overlay, extent=extent)
        axes[2].set_title("Uncertainty overlay")

        color_axis = axes[1]

    else:
        axes[0].imshow(rgba, extent=extent)
        axes[0].set_title("Patch uncertainty · No source image")

        axes[1].imshow(
            observed,
            cmap="Greys",
            extent=extent,
            vmin=0,
            vmax=1,
        )
        axes[1].set_title("Observed patch coverage")

        color_axis = axes[0]

    for axis in axes:
        axis.set(
            xlabel="Level-0 x (pixels)",
            ylabel="Level-0 y (pixels)",
        )
        style_axis(axis)

    colorbar = figure.colorbar(
        ScalarMappable(
            norm=Normalize(0, 0.25),
            cmap="magma",
        ),
        ax=color_axis,
        fraction=0.05,
        label="Patch probability variance · MC Dropout",
    )

    colorbar.set_ticks(
        [0, 0.05, 0.10, 0.15, 0.20, 0.25]
    )

    colorbar.ax.tick_params(labelcolor=MUTED)
    colorbar.ax.yaxis.label.set_color(MUTED)

    figure.suptitle(
        title or f"{slide} · Patch uncertainty",
        fontsize=12,
    )

    save_figure(
        figure,
        output / "uncertainty_overview",
    )

    metadata = {
        "slide_id": slide,
        "slide_dimensions_level0": list(dimensions),
        "patch_size_level0": float(footprint),
        "raster_size": list(size),
        "patches": len(variance),
        "mc_samples": mc_samples,
        "covered_pixels": int(observed.sum()),
        "maximum_coverage": int(coverage.max()),
        "variance_min": float(variance.min()),
        "variance_max": float(variance.max()),
        "variance_mean": float(variance.mean()),
        "display_vmin": 0.0,
        "display_vmax": 0.25,
        "display_colormap": "magma",
        "unsampled_regions": (
            "NaN in numeric map and transparent in heatmap; "
            "no extrapolation or smoothing."
        ),
        "overlapping_footprints": "Arithmetic mean of patch variances.",
        "overlay_generated": overlay is not None,
        "alpha": alpha,
        "source_uncertainty_sha256": hash_file(uncertainty_csv),
        "source_preprocessing_sha256": hash_file(
            preprocessing / "result.json"
        ),
        "source_coordinates_sha256": hash_file(
            preprocessing / "coordinates.npy"
        ),
        "source_thumbnail_sha256": (
            hash_file(thumbnail_path)
            if thumbnail_path
            else None
        ),
        "interpretation": (
            "Patch-level MC Dropout predictive variance. "
            "Not a tumor segmentation or clinical diagnosis."
        ),
    }

    atomic_json(
        output / "uncertainty_map.json",
        metadata,
    )

    return metadata
