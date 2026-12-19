"""Check the current branch report without access to patient-level predictions."""

import csv
import hashlib
import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from scripts.build_readme_figures import render, render_comparison

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
RUN = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))
MODEL = RUN["model"].lower()
SEEDS = {"2", "3", "5", "7", "11"}


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_published_scope():
    assert MODEL in {"a", "x", "y"}
    assert (ROOT / "src/lung_wsi_mil/workflows" / f"model_{MODEL}.py").is_file()
    assert not any(path.is_dir() for path in RESULTS.iterdir())
    allowed = {"a", MODEL}
    for path in RESULTS.glob("*.csv"):
        for record in read(path.name):
            if "seed" in record:
                assert record["seed"] in SEEDS
            if "model" in record:
                assert record["model"] in allowed
            if "contrast" in record:
                assert record["contrast"] in (
                    allowed | ({f"{MODEL} - a"} if MODEL != "a" else set())
                )
    if MODEL == "x":
        assert RUN["evaluation"]["protocol"]["baseline"] == RUN["reference"]["fingerprint"]
        stress = read("stress.csv")
        assert len(stress) == 120
        assert {(r["seed"], r["condition"], r["model"]) for r in stress} == {
            (s, f"{family}-{n}", m)
            for s in SEEDS
            for family in ("stain", "defocus", "jpeg", "noise")
            for n in (1, 2, 3)
            for m in allowed
        }
    if MODEL == "y":
        assert RUN["evaluation"]["protocol"]["parent"] == RUN["training"]["fingerprint"]
        assert len(read("calibration.csv")) == 15
        policies = read("policies.csv")
        assert len(policies) == 30
        for row in policies:
            assert float(row["risk"]) == pytest.approx(int(row["errors"]) / int(row["accepted"]))


def test_checkpoint_history_and_selection():
    epochs = read("epochs.csv")
    fits = read("checkpoints.csv")
    assert len(epochs) == RUN["epochs"]
    assert len(fits) == RUN["fits"] == 25
    assert {(r["seed"], r["fold"]) for r in fits} == {
        (s, str(f)) for s in SEEDS for f in range(1, 6)
    }
    for seed in SEEDS:
        used = [r for r in fits if r["seed"] == seed and r["used_for_test"] == "True"]
        assert len(used) == (1 if MODEL == "a" else 5)
    for fit in fits:
        history = [r for r in epochs if r["seed"] == fit["seed"] and r["fold"] == fit["fold"]]
        assert [int(r["epoch"]) for r in history] == list(range(1, int(fit["epochs_run"]) + 1))
        best = history[int(fit["best_epoch"]) - 1]
        for metric in ("validation_loss", "validation_auroc"):
            assert float(fit[metric]) == pytest.approx(float(best[metric]))


def test_repeated_splits_and_summary():
    splits = {r["seed"]: int(r["test"]) for r in read("splits.csv")}
    assert set(splits) == SEEDS
    assert sum(splits.values()) == RUN["test_observations"] == 699
    rows = read("test.csv")
    summary = {r["model"]: r for r in read("summary.csv")}
    assert set(summary) == {"a", MODEL}
    assert len(rows) == len(summary) * len(SEEDS)
    for name, result in summary.items():
        subset = [r for r in rows if r["model"] == name]
        assert {r["seed"]: int(r["n"]) for r in subset} == splits
        for key in (
            "auc",
            "ap",
            "accuracy",
            "sensitivity",
            "specificity",
            "brier",
            "aurc",
            "nll",
            "ece",
            "ba",
            "error_auc",
        ):
            assert float(result[key]) == pytest.approx(
                statistics.mean(float(r[key]) for r in subset)
            )
        assert float(result["auc_sd"]) == pytest.approx(
            statistics.stdev(float(r["auc"]) for r in subset)
        )
        for key in ("tp", "tn", "fp", "fn"):
            assert int(result[key]) == sum(int(r[key]) for r in subset)
    for row in read("intervals.csv"):
        key = row["metric"]
        if row["scope"] == "clean" and key in {"auc", "brier", "aurc", "accuracy"}:
            names = row["contrast"].split(" - ")
            expected = float(summary[names[0]][key])
            if len(names) == 2:
                expected -= float(summary[names[1]][key])
            assert float(row["estimate"]) == pytest.approx(expected)


def test_published_files_and_plot():
    entries = (RESULTS / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    hashes = {line.split()[1]: line.split()[0] for line in entries}
    assert set(hashes) == {p.name for p in RESULTS.iterdir()} - {"README.md", "SHA256SUMS"}
    for name, expected in hashes.items():
        assert hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() == expected
    svg = (RESULTS / "test.svg").read_text(encoding="utf-8")
    assert svg == render(RESULTS / "test.csv")
    assert not ET.fromstring(svg).findall(".//{*}rect")
    paired = (RESULTS / "comparison.svg").read_text(encoding="utf-8")
    assert paired == render_comparison(RESULTS / "risk-coverage.csv")
    assert not ET.fromstring(paired).findall(".//{*}rect")
