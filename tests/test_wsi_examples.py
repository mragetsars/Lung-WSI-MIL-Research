"""Verify the public held-out illustrations against the split and report."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.build_wsi_examples import comparison_svg

from lung_wsi_mil.robustness.conditions import CONDITIONS, SlidePerturbation

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/examples"
RECORD = json.loads((FOLDER / "samples.json").read_text(encoding="utf-8"))
CASES = RECORD["examples"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_examples_belong_to_the_published_holdout():
    metadata = json.loads((ROOT / "metadata/source/gdc_metadata_snapshot.json").read_bytes())
    public = {
        row["file_id"]: row["md5sum"]
        for row in metadata["data"]["hits"]
        if row["access"] == "open"
        and row["state"] == "released"
        and row["data_type"] == "Slide Image"
    }

    assert [case["reference"] for case in CASES] == ["Tumor", "Normal"]
    patients = set()
    for case in CASES:
        split = ROOT / "splits" / f"seed_{case['seed']}" / "test.csv"
        (match,) = [row for row in rows(split) if row["file_id"] == case["file_id"]]
        patients.add(match["patient_id"])
        assert case["file_id"] in public
        assert match["label"] == case["reference"]
        assert public[case["file_id"]] == match["expected_md5"] == case["source_md5"]
    assert len(patients) == 2
    assert (
        RECORD["model"] == json.loads((ROOT / "docs/results/provenance.json").read_bytes())["model"]
    )
    assert (FOLDER / "paired.svg").read_text(encoding="utf-8") == comparison_svg(CASES)
    for doc in (ROOT, FOLDER):
        assert "paired.svg" in (doc / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["reference"])
def test_peak_patch_and_slide_prediction(case):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = (FOLDER / "README.md").read_text(encoding="utf-8")
    p = case["probability_tumor"]
    assert 0 <= p <= 1
    assert case["prediction"] == ("Tumor" if p >= 0.5 else "Normal")
    assert case["prediction"] == case["reference"]
    for score in (p, case["baseline"]):
        assert 0 <= score <= 1
        assert f"{score:.2%}" in readme and f"{score:.2%}" in page
    assert case["file_id"] in page
    width, height = case["dimensions"]
    side = case["patch_size_level0"]
    patches = case["patches"]
    assert len({(x, y) for x, y, _ in patches}) == len(patches)
    # The retained grid includes edge tiles. Only the displayed extent is clipped.
    assert all(0 <= x < width and 0 <= y < height and w >= 0 for x, y, w in patches)
    assert all(x % side == y % side == 0 for x, y, _ in patches)
    left, top, _ = patches[case["peak_index"]]
    assert left + side <= width and top + side <= height
    assert sum(w for _, _, w in patches) == pytest.approx(1.0)
    weights = [w for _, _, w in patches]
    assert case["peak_index"] == weights.index(max(weights))
    assert f"{max(weights):.2%}" in page
    prefix = case["reference"].lower()
    for part in ["slide", "map", "patch"]:
        name = f"{prefix}-{part}.png"
        assert name in page
        with Image.open(FOLDER / name) as image:
            if part == "patch":
                assert image.size == (512, 512)
                assert hashlib.sha256(image.tobytes()).hexdigest() == case["patch_pixels_sha256"]
            else:
                assert image.getchannel("A").getextrema() == (0, 255)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["reference"])
def test_input_transform_and_paired_scores(case):
    inventory = rows(ROOT / "metadata/dataset_inventory.csv")
    (slide,) = [r["slide_id"] for r in inventory if r["file_id"] == case["file_id"]]
    prefix = case["reference"].lower()
    positive = case["reference"] == "Tumor"
    assert (case["baseline"] >= 0.5) == positive
    assert set(case["conditions"]) == set(CONDITIONS)
    assert all(0 <= p <= 1 for score in case["conditions"].values() for p in score.values())
    scores = case["conditions"][case["condition"]]
    assert (scores["a"] >= 0.5) != positive
    assert (scores["x"] >= 0.5) == positive
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for p in scores.values():
        assert f"{p:.2%}" in readme
    coords = np.array([p[:2] for p in case["patches"]])
    index = case["peak_index"]
    with Image.open(FOLDER / f"{prefix}-patch.png") as tile:
        pixels = np.array(tile)
    names = [case["condition"]]
    if prefix == "normal":
        names.extend(["jpeg-3", "noise-3"])
    for name in names:
        transform = SlidePerturbation(name, slide, coords)
        assert transform.mask[index]
        if name == case["condition"]:
            assert int(transform.mask.sum()) == case["affected"]
            assert f"{prefix}-{name}.png" in readme
        with Image.open(FOLDER / f"{prefix}-{name}.png") as result:
            np.testing.assert_array_equal(transform.apply(pixels, index), np.array(result))


def test_paired_robustness_counts():
    paired = rows(FOLDER / "paired.csv")
    clean = {(r["seed"], r["model"]): int(r["n"]) for r in rows(ROOT / "docs/results/test.csv")}
    stress = {
        (r["seed"], r["model"], r["condition"]): r for r in rows(ROOT / "docs/results/stress.csv")
    }
    assert len(paired) * 2 == len(stress)
    assert len({(r["seed"], r["condition"]) for r in paired}) == len(paired)
    totals = {}
    for r in paired:
        seed, condition = r["seed"], r["condition"]
        n = int(r["clean_both_correct"])
        assert totals.setdefault(seed, n) == n
        assert n == sum(
            int(r[k]) for k in ("both_correct", "only_x_correct", "only_a_correct", "both_wrong")
        )
        # Errors on this subset can only be a subset of all new errors.
        for model, other in [("a", "x"), ("x", "a")]:
            result = stress[seed, model, condition]
            missed = int(r["both_wrong"]) + int(r[f"only_{other}_correct"])
            new_errors = round(float(result["new_errors"]) * clean[seed, model])
            assert missed <= new_errors <= missed + clean[seed, model] - n
    assert sum(totals.values()) == 646


def test_panel_checksums():
    manifest = (FOLDER / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {line.split()[1]: line.split()[0] for line in manifest}
    assert set(files) == {
        p.name for p in FOLDER.iterdir() if p.suffix in {".png", ".svg", ".csv", ".json"}
    }
    for name, digest in files.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest
