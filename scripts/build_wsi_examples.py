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

from lung_wsi_mil.robustness.conditions import SlidePerturbation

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


def export(case, thumbnail, tile, output, slide_id):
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
        width, height = case["dimensions"]
        scale = max(overview.size) / max(width, height)
        if abs(width * scale - overview.width) > 1 or abs(height * scale - overview.height) > 1:
            raise ValueError("Thumbnail geometry differs from the recorded slide.")
        draw_panel(case, output / f"{prefix}-slide.png", np.asarray(overview))
    draw_panel(case, output / f"{prefix}-map.png")
    Image.fromarray(tile).save(output / f"{prefix}-patch.png")

    coords = np.array([row[:2] for row in case["patches"]], dtype=np.int64)
    for name in ["stain-3", "defocus-3", "jpeg-3", "noise-3"]:
        transform = SlidePerturbation(name, slide_id, coords)
        if not transform.mask[case["peak_index"]]:
            if name == case["condition"]:
                raise ValueError("Selected tile was not exposed to this condition.")
            continue
        if name == case["condition"] or prefix == "normal" and name in {"jpeg-3", "noise-3"}:
            rgb = transform.apply(tile, case["peak_index"])
            Image.fromarray(rgb).save(output / f"{prefix}-{name}.png")


def comparison_svg(cases):
    """Display paired slide scores on identical probability axes."""
    title = "Models A and X under four severe perturbations"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 385" role="img" aria-labelledby="title description">',
        f'<title id="title">{title}</title>',
        '<desc id="description">A uses diamonds and X uses circles. Each pair represents the same slide and perturbation.</desc>',
        "<style>",
        "text {font: 16px sans-serif;fill:#222; font-variant-numeric: tabular-nums}",
        ".head {font-weight:bold}",
        "line {stroke:#888;stroke-opacity:0.33}",
        ".threshold {stroke:#888;stroke-opacity:1;stroke-dasharray:5 4}",
        "path {fill:#555}",
        "circle {fill:#1f77b4}",
        "@media (prefers-color-scheme: dark) {text {fill:#eee} path {fill:#ccc} circle {fill:#75b9e6}}",
        "</style>",
    ]

    def label(x, y, value, align="middle", style=""):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" class="{style}">{value}</text>')

    def point(x, y, kind):
        if kind == "a":
            out.append(f'<path d="M{x:.2f} {y - 7}l7 7-7 7-7-7Z"/>')
        else:
            out.append(f'<circle cx="{x:.2f}" cy="{y}" r="6"/>')

    label(470, 23, title, style="head")
    for column, case in enumerate(cases):
        offset = column * 470
        left = offset + 104
        width = 278
        label(offset + 235, 60, case["reference"] + " slide", style="head")
        for tick in range(5):
            x = left + tick * width / 4
            style = "threshold" if tick == 2 else ""
            out.append(f'<line x1="{x}" y1="94" x2="{x}" y2="335" class="{style}"/>')
            label(x, 86, f"{tick * 25}%")
        for x, key, model in [(offset + 407, "a", "A"), (offset + 450, "x", "X")]:
            point(x - 13, 55, key)
            label(x + 4, 60, model)
        clean = {"a": case["baseline"], "x": case["probability_tumor"]}
        scores = case["conditions"]
        rows = [
            ("Original", clean),
            ("H&amp;E shift", scores["stain-3"]),
            ("Blur", scores["defocus-3"]),
            ("JPEG", scores["jpeg-3"]),
            ("Noise", scores["noise-3"]),
        ]
        for j, (name, values) in enumerate(rows):
            y = 117 + j * 49
            label(left - 13, y + 5, name, "end")
            out.append(f'<line x1="{left}" y1="{y}" x2="{left + width}" y2="{y}"/>')
            for key, dy in [("a", -8), ("x", 9)]:
                point(left + width * values[key], y + dy, key)
                label(offset + 459, y + dy + 5, f"{values[key]:.2%}", "end")
    label(470, 372, "Tumor probability   •   Dashed line at the 50% classification threshold")
    out.append("</svg>")
    return "\n".join(out) + "\n"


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
    cases = json.loads((EXAMPLES / "samples.json").read_text(encoding="utf-8"))["examples"]
    for case in cases:
        root = args.patch_root / "slides" / slides[case["file_id"]]
        with h5py.File(root / "augmentation/patch_views.h5", "r") as source:
            expected = np.array([row[:2] for row in case["patches"]])
            if not np.array_equal(source["coords"][:], expected):
                raise ValueError("Patch coordinates or order differ from the recorded bag.")
            tile = source["images"][0, case["peak_index"]]
        export(
            case,
            root / "preprocessing/qc/thumbnail.png",
            tile,
            args.output,
            slides[case["file_id"]],
        )

    (args.output / "paired.svg").write_text(comparison_svg(cases), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
