"""Rebuild the two held-out illustrations from verified study inputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"


def draw_panel(case, dest, image=None):
    """Use one level-zero coordinate system for the slide, frame and attention cells."""
    width, height = case["dimensions"]
    side = case["patch_size_level0"]
    patches = case["patches"]
    x, y, peak = patches[case["peak_index"]]
    figure = Figure(figsize=(5, 5), dpi=144)
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.01, 0.01, 0.98, 0.98))
    axes.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
    axes.set_axis_off()
    if image is None:
        # Transparent areas outside the scored patches carry no attention value.
        for left, top, value in patches:
            axes.add_patch(
                Rectangle(
                    (left, top),
                    side,
                    side,
                    facecolor=colormaps["viridis"](value / peak),
                    edgecolor="#bbbbbb",
                    linewidth=0.45,
                )
            )
    else:
        axes.imshow(
            image, extent=(0, width, height, 0), origin="upper", interpolation="antialiased"
        )
    for color, thickness in [("white", 6), ("black", 3)]:
        axes.add_patch(
            Rectangle(
                (x, y),
                side,
                side,
                facecolor="none",
                edgecolor=color,
                linewidth=thickness,
                clip_on=False,
            )
        )
    figure.savefig(dest, transparent=True, dpi=144, metadata={"Software": "Matplotlib"})
    figure.clear()


def export(case, thumbnail, tile, output):
    if hashlib.sha256(thumbnail.read_bytes()).hexdigest() != case["thumbnail_sha256"]:
        raise ValueError("Thumbnail does not match the recorded slide.")
    if (
        tile.shape != (512, 512, 3)
        or hashlib.sha256(tile.tobytes()).hexdigest() != case["patch_pixels_sha256"]
    ):
        raise ValueError("Original patch does not match the peak attention index.")
    prefix = case["reference"].lower()
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(thumbnail) as overview:
        draw_panel(case, output / f"{prefix}-slide.png", np.asarray(overview))
    draw_panel(case, output / f"{prefix}-map.png")
    Image.fromarray(tile).save(output / f"{prefix}-patch.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patch-root", required=True, type=Path, help="Directory containing slides/."
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Directory for regenerated panels."
    )
    args = parser.parse_args()
    with (ROOT / "metadata/dataset_inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        slides = {r["file_id"]: r["slide_id"] for r in csv.DictReader(stream)}
    for case in json.loads((EXAMPLES / "samples.json").read_text(encoding="utf-8"))["examples"]:
        root = args.patch_root / "slides" / slides[case["file_id"]]
        with h5py.File(root / "augmentation/patch_views.h5", "r") as source:
            expected = np.array([row[:2] for row in case["patches"]])
            if not np.array_equal(source["coords"][:], expected):
                raise ValueError("Patch coordinates or order differ from the recorded bag.")
            tile = source["images"][0, case["peak_index"]]
        export(case, root / "preprocessing/qc/thumbnail.png", tile, args.output)


if __name__ == "__main__":
    main()
