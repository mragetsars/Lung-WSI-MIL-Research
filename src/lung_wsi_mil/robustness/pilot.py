"""Inspect image and representation changes in pilot slides outside every outer test."""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch

from lung_wsi_mil.experiments.artifacts import atomic_csv, atomic_json, hash_file
from lung_wsi_mil.features.hdf5_pipeline import _load_encoder
from lung_wsi_mil.robustness.conditions import CONDITIONS, LEVELS, SlidePerturbation, rng_for
from lung_wsi_mil.robustness.encoding import encode_rgb

matplotlib.use("Agg")


def run_pilot(*, patch_root, selection, splits, weights, output, patches_per_slide=8):
    from matplotlib import pyplot as plt

    def rows(path):
        with path.open(newline="", encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))

    outer_tests = [splits / f"seed_{seed}" / "test.csv" for seed in (2, 3, 5, 7, 11)]
    test_patients = {row["patient_id"] for path in outer_tests for row in rows(path)}
    pilot = [row for row in rows(selection) if row["patient_id"] not in test_patients]
    if not pilot or patches_per_slide < 1:
        raise ValueError("Pilot needs eligible development slides and a positive patch count.")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = _load_encoder(weights, "cpu")
    records, exemplars, sources = [], [], {}
    for row in pilot:
        slide = row["slide_id"]
        source = patch_root / "slides" / slide / "augmentation/patch_views.h5"
        sources[slide] = hash_file(source)
        with h5py.File(source, "r") as file:
            coords = file["coords"][:]
            indices = np.sort(
                rng_for(slide, "pilot").choice(
                    len(coords), min(len(coords), patches_per_slide), replace=False
                )
            )
            clean = file["images"][0, indices]
        original = encode_rgb(model, clean, "cpu")
        targeted = SlidePerturbation("defocus-1", slide, coords).mask[indices]
        example_position = int(np.flatnonzero(targeted)[0]) if targeted.any() else 0
        example_index = int(indices[example_position])
        example = {"clean": clean[example_position]}
        for condition in CONDITIONS:
            transform = SlidePerturbation(condition, slide, coords)
            changed = np.stack(
                [
                    transform.apply(rgb, int(index))
                    for rgb, index in zip(clean, indices, strict=True)
                ]
            )
            mask = transform.mask[indices]
            disturbed = original.copy()
            if mask.any():
                disturbed[mask] = encode_rgb(model, changed[mask], "cpu")
            relative = np.linalg.norm(disturbed - original, axis=1) / np.maximum(
                np.linalg.norm(original, axis=1), 1e-8
            )
            for index, included, distance, before, after in zip(
                indices, mask, relative, clean, changed, strict=True
            ):
                records.append(
                    {
                        "slide_id": slide,
                        "patch_index": int(index),
                        "condition": condition,
                        "targeted": int(included),
                        "pixel_mae": float(np.abs(before.astype(np.float32) - after).mean()),
                        "relative_embedding_l2": float(distance),
                    }
                )
            example[condition] = changed[example_position]
            print(f"{slide} {condition}", flush=True)
        exemplars.append((slide, example_index, example))
    atomic_csv(output / "patch_diagnostics.csv", records)
    import pandas as pd

    frame = pd.DataFrame(records)
    group = frame[frame.targeted == 1].groupby("condition")
    medians = group[["pixel_mae", "relative_embedding_l2"]].median().assign(n=group.size())
    medians.reindex(CONDITIONS).to_csv(output / "targeted_patch_medians.csv", float_format="%.6f")
    slide, index, images = exemplars[0]
    fig, axes = plt.subplots(4, 4, figsize=(9, 9.5), layout="constrained")
    for axes_row, family in zip(axes, LEVELS, strict=True):
        for axis, key in zip(
            axes_row, ["clean", *(f"{family}-{n}" for n in (1, 2, 3))], strict=True
        ):
            axis.imshow(images[key])
            axis.set_title(key.title())
            axis.axis("off")
    fig.suptitle(f"Development patch | {slide} | index {index}")
    fig.savefig(output / "patch_examples.png", dpi=240, transparent=True)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    for family in LEVELS:
        values = medians["relative_embedding_l2"].reindex([f"{family}-{n}" for n in (1, 2, 3)])
        ax.plot([1, 2, 3], values, marker="o", label=family.title())
    ax.set(
        xlabel="Severity within corruption family", ylabel="Median relative embedding displacement"
    )
    ax.set_xticks([1, 2, 3])
    ax.legend(frameon=False)
    fig.savefig(output / "encoder_displacement.svg", transparent=True)
    fig.savefig(output / "encoder_displacement.png", dpi=300, transparent=True)
    plt.close(fig)
    atomic_json(
        output / "pilot.json",
        {
            "scope": "Development-only, real patch and encoder diagnostics",
            "selection_sha256": hash_file(selection),
            "sources": sources,
            "outer_test_sha256": {str(path): hash_file(path) for path in outer_tests},
            "weights_sha256": hash_file(weights),
            "sampled_patches": len(records) // len(CONDITIONS),
            "example": {"slide": slide, "patch_index": index},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("patch-root", "selection", "splits", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--patches-per-slide", type=int, default=8)
    run_pilot(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
