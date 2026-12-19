"""Verify the public held-out illustrations against the split and report."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scripts.build_wsi_examples import comparison_svg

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
def test_dropout_draws_and_referral(case):
    (rule,) = [
        row
        for row in rows(ROOT / "docs/results/calibration.csv")
        if int(row["seed"]) == case["seed"] and float(row["target"]) == case["target"]
    ]
    draws = np.array(case["fold_draws"])
    assert draws.shape == (5, 30)
    assert draws.size == case["draws"] == 150
    assert np.all((0 <= draws) & (draws <= 1))
    np.testing.assert_allclose(draws.mean(axis=1), case["fold_means"])
    assert int((draws >= 0.5).sum()) == case["draws_above_threshold"]
    assert draws.var() == pytest.approx(case["variance"])
    assert case["threshold"] == pytest.approx(float(rule["threshold"]))
    raw = draws.mean()
    assert raw == pytest.approx(case["mean_probability"])
    z = float(rule["slope"]) * math.log(raw / (1 - raw)) + float(rule["bias"])
    assert case["probability_tumor"] == pytest.approx(1 / (1 + math.exp(-z)))
    assert (case["baseline"] >= 0.5) != (case["reference"] == "Tumor")
    for key, prefix, limit in [
        ("probability_tumor", "", "threshold"),
        ("baseline", "baseline_", "baseline_cutoff"),
    ]:
        p = case[key]
        entropy = -p * math.log(p) - (1 - p) * math.log(1 - p)
        assert case[prefix + "entropy"] == pytest.approx(entropy)
        assert case[prefix + "decision"] == ("Accept" if entropy <= case[limit] else "Refer")
    assert case["decision"] == ("Accept" if case["reference"] == "Tumor" else "Refer")


def test_paired_uncertainty_counts():
    paired = rows(FOLDER / "paired.csv")
    test = {(r["seed"], r["model"]): r for r in rows(ROOT / "docs/results/test.csv")}
    risk = {
        (r["seed"], r["model"]): r
        for r in rows(ROOT / "docs/results/risk-coverage.csv")
        if float(r["budget"]) == 0.8
    }
    policy = {
        (r["seed"], r["model"]): r
        for r in rows(ROOT / "docs/results/policies.csv")
        if float(r["target"]) == 0.8
    }
    assert len(paired) == len({r["seed"] for r in paired}) == 5
    for r in paired:
        seed = r["seed"]
        n = int(r["n"])
        assert n == sum(
            int(r[k]) for k in ("both_correct", "only_y_correct", "only_a_correct", "both_wrong")
        )
        assert int(policy[seed, "a"]["errors"]) == sum(
            int(v) for k, v in r.items() if k.startswith("a_accepted_errors_")
        )
        assert int(r["a_accepted_errors_repeated_by_y"]) <= int(policy[seed, "y"]["errors"])
        for model, other in [("a", "y"), ("y", "a")]:
            full = test[seed, model]
            assert int(full["n"]) == n
            assert int(full["fp"]) + int(full["fn"]) == int(r["both_wrong"]) + int(
                r[f"only_{other}_correct"]
            )
            item = risk[seed, model]
            assert round(0.8 * n) == int(item["accepted"]) == int(r["rank_budget"])
            assert int(r[f"{model}_rank_errors"]) == pytest.approx(
                float(item["risk"]) * int(item["accepted"])
            )
    assert sum(int(r["rank_budget"]) for r in paired) == 559


def test_panel_checksums():
    manifest = (FOLDER / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    files = {line.split()[1]: line.split()[0] for line in manifest}
    assert set(files) == {
        p.name for p in FOLDER.iterdir() if p.suffix in {".png", ".svg", ".csv", ".json"}
    }
    for name, digest in files.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest
