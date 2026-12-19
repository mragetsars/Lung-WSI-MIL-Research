"""Verify the public held-out illustrations against the split and report."""

import csv
import hashlib
import json
import math
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs/examples"
RECORD = json.loads((FOLDER / "samples.json").read_text(encoding="utf-8"))
CASES = RECORD["examples"]


def test_examples_belong_to_the_published_holdout():
    metadata = json.loads((ROOT / "metadata/source/gdc_metadata_snapshot.json").read_bytes())
    public = {
        row["file_id"]
        for row in metadata["data"]["hits"]
        if row["access"] == "open"
        and row["state"] == "released"
        and row["data_type"] == "Slide Image"
    }
    split = ROOT / "splits" / f"seed_{RECORD['seed']}" / "test.csv"
    with split.open(encoding="utf-8-sig", newline="") as stream:
        held_out = {row["file_id"]: row for row in csv.DictReader(stream)}
    assert [case["reference"] for case in CASES] == ["Tumor", "Normal"]
    assert len({held_out[case["file_id"]]["patient_id"] for case in CASES}) == 2
    for case in CASES:
        assert case["file_id"] in public
        assert held_out[case["file_id"]]["label"] == case["reference"]
    assert (
        RECORD["model"] == json.loads((ROOT / "docs/results/provenance.json").read_bytes())["model"]
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["reference"])
def test_peak_patch_and_slide_prediction(case):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = (FOLDER / "README.md").read_text(encoding="utf-8")
    p = case["probability_tumor"]
    assert 0 <= p <= 1
    assert case["prediction"] == ("Tumor" if p >= 0.5 else "Normal")
    assert f"P(Tumor) {p:.2%}" in readme and f"{p:.2%}" in page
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
        assert f"docs/examples/{name}" in readme
        with Image.open(FOLDER / name) as image:
            if part == "patch":
                assert image.size == (512, 512)
                assert hashlib.sha256(image.tobytes()).hexdigest() == case["patch_pixels_sha256"]
            else:
                assert image.getchannel("A").getextrema() == (0, 255)
    if RECORD["model"] == "A":
        assert p + case["p_normal"] == pytest.approx(1.0)
    elif RECORD["model"] == "X":
        assert set(case["jpeg"]) == {"80", "55", "30"}
        assert all(f"{v:.2%}" in page for v in case["jpeg"].values())
    else:
        with (ROOT / "docs/results/calibration.csv").open(newline="", encoding="utf-8") as stream:
            rule = next(
                row
                for row in csv.DictReader(stream)
                if int(row["seed"]) == RECORD["seed"] and float(row["target"]) == case["target"]
            )
        assert case["draws"] == 150
        assert case["threshold"] == float(rule["threshold"])
        raw = case["mean_probability"]
        z = float(rule["slope"]) * math.log(raw / (1 - raw)) + float(rule["bias"])
        assert p == pytest.approx(1 / (1 + math.exp(-z)))
        entropy = -p * math.log(p) - (1 - p) * math.log(1 - p)
        assert case["entropy"] == pytest.approx(entropy)
        assert case["decision"] == ("Accept" if entropy <= case["threshold"] else "Refer")


def test_panel_checksums():
    manifest = (FOLDER / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {line.split()[1]: line.split()[0] for line in manifest}
    assert set(files) == {p.name for p in FOLDER.glob("*.png")} | {"samples.json"}
    for name, digest in files.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest
