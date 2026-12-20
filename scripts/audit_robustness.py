"""Patient-paired, exploratory analyses of the final A and X experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lung_wsi_mil.experiments.artifacts import fingerprint, hash_file, verify_stage
from lung_wsi_mil.robustness.conditions import CONDITIONS

KEY = ["seed", "patient_id", "slide_id", "y_true"]
BASE = ["a", "fold_mean", "optimizer", "multiview", "x"]
SINGLE = ["single_optimizer", "single_multiview", "single_x"]
OMIT = ["omit_jpeg", "omit_stain", "omit_defocus"]
EXTRA = ["gamma_1.5", "horizontal_9px"]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_bytes())


def original(baseline, experiment, report):
    prov = load(report / "provenance.json")
    for folder, checksum, fp in [
        (
            baseline / "test",
            prov["reference"]["test"]["manifest_sha256"],
            prov["reference"]["fingerprint"],
        ),
        (experiment, prov["evaluation"]["manifest_sha256"], prov["evaluation"]["run_fingerprint"]),
    ]:
        require(hash_file(folder / "complete.json") == checksum, "Stage manifest mismatch")
        verify_stage(folder, run_fingerprint=fp)
    protocol = load(experiment / "protocol.json")
    require(fingerprint(protocol) == prov["evaluation"]["run_fingerprint"], "Wrong evaluation")
    arms = {tuple(v): k for k, v in protocol["arms"].items()}
    test = pd.read_csv(baseline / "test" / "predictions_all_seeds.csv")
    d = pd.read_csv(experiment / "predictions.csv")
    require(
        hash_file(experiment / "predictions.csv") == prov["prediction_file_sha256"]["x"],
        "Incorrect scores",
    )
    rename = {
        "a5_single": "a",
        "a5": "fold_mean",
        arms[1, 0.0]: "optimizer",
        arms[4, 0.0]: "multiview",
        arms[4, 2.0]: "x",
    }
    rename.update({k + "_single": "single_" + v for k, v in rename.items() if v in BASE[2:]})
    d = d.rename(columns=rename)[KEY + ["condition"] + BASE + SINGLE]
    test = test.set_index(KEY, verify_integrity=True).probability_tumor
    require(len(test) == 699 and len(d) == 9087, "Incorrect test size")
    clean = d.condition == "clean"
    p = test.reindex(pd.MultiIndex.from_frame(d.loc[clean, KEY])).to_numpy()
    np.testing.assert_allclose(d.loc[clean, "a"], p, atol=1e-6, rtol=0)
    d.loc[clean, "a"] = p
    return d


def join_extra(d, holdout, shifts):
    if holdout:
        design = load(holdout / "design.json")
        verify_stage(holdout, run_fingerprint=fingerprint(design))
        h = pd.read_csv(holdout / "scores.csv")
        keys = KEY + ["condition"]
        require(len(h) == len(d), "Holdout count")
        d = d.merge(h, on=keys, validate="one_to_one", how="left")
        require(d[OMIT].notna().all().all(), "Unmatched holdout rows")
    if shifts:
        seal = load(shifts / "complete.json")
        require(
            hash_file(shifts / "scores.csv") == seal["sha256"]
            and hash_file(shifts / "plan.json") == seal["plan"],
            "Shift seal",
        )
        v = pd.read_csv(shifts / "scores.csv")
        require(set(v.condition) == set(EXTRA), "Shift names")
        d = pd.concat([d, v], ignore_index=True)
    return d


def validate(d):
    clean = d[d.condition == "clean"]
    require(
        len(clean) == 699 and clean.slide_id.nunique() == 466 and clean.patient_id.nunique() == 250,
        "Test identities",
    )
    require(not clean.duplicated(["seed", "slide_id"]).any(), "Duplicate slide key")
    require(set(clean.seed) == {2, 3, 5, 7, 11} and set(clean.y_true) == {0, 1}, "Splits or labels")
    expected = set(clean[KEY].itertuples(index=False, name=None))
    for cond, g in d.groupby("condition"):
        require(
            len(g) == 699 and set(g[KEY].itertuples(index=False, name=None)) == expected,
            "Incomplete pairing",
        )
        cols = ["a", "x"] if cond in EXTRA else BASE + SINGLE + [m for m in OMIT if m in d]
        p = g[cols].to_numpy()
        require(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Invalid probability")
    required = set(CONDITIONS) | {"clean"}
    require(
        set(d.condition) in (required, required | set(EXTRA)) and d.condition.notna().all(),
        "Conditions",
    )


def weighted_auc(y, p, w):
    """Positive vs negative weighted concordance. Award half credit for ties."""
    order = np.argsort(p, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    wc = w[:, order]
    yp = y[order].astype(np.float32)
    pos = np.add.reduceat(wc * yp, starts, axis=1)
    neg = np.add.reduceat(wc * (1 - yp), starts, axis=1)
    den = pos.sum(axis=1) * neg.sum(axis=1)
    require(den.min() > 0, "Single-class resample")
    return (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1) / den.astype(float)


def interval(v):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return dict(estimate=v[0], lo=lo, hi=hi)


def measure(d, models):
    patients = sorted(d.patient_id.unique())
    n = len(patients)
    mapping = {v: i for i, v in enumerate(patients)}
    weights = np.vstack(
        [
            np.ones((1, n)),
            np.random.default_rng(54421).multinomial(n, np.full(n, 1 / n), size=10000),
        ]
    ).astype(np.float32)
    draws = {}
    by_seed = []
    for condition, block in d.groupby("condition"):
        for seed, g in block.groupby("seed"):
            y = g.y_true.to_numpy()
            w = weights[:, g.patient_id.map(mapping).to_numpy()]
            for m in ["a", "x"] if condition in EXTRA else models:
                p = g[m].to_numpy()
                auc = weighted_auc(y, p, w)
                np.testing.assert_allclose(auc[0], roc_auc_score(y, p), atol=1e-10)
                draws.setdefault((condition, m), []).append(auc)
                by_seed.append(
                    dict(
                        seed=seed,
                        condition=condition,
                        arm=m,
                        n=len(y),
                        auc=auc[0],
                        sensitivity=(p[y == 1] >= 0.5).mean(),
                        specificity=(p[y == 0] < 0.5).mean(),
                        accuracy=((p >= 0.5) == y).mean(),
                        brier=np.mean((y - p) ** 2),
                    )
                )
        print("Checked", condition, flush=True)
    return pd.DataFrame(by_seed), {k: np.mean(v, axis=0) for k, v in draws.items()}


def summaries(df, draws, models):
    original = tuple(CONDITIONS)
    scopes = {"all": original, "without_jpeg": [k for k in original if not k.startswith("jpeg-")]}
    for f in ("jpeg", "stain", "defocus", "noise"):
        scopes[f] = [k for k in original if k.startswith(f + "-")]
    scopes.update({f: [f] for f in EXTRA if (f, "a") in draws})
    metrics = []
    comparisons = []
    for name, conditions in scopes.items():
        subset = ["a", "x"] if name in EXTRA else models
        stressed = {}
        for m in subset:
            clean = draws["clean", m]
            scores = np.mean([draws[c, m] for c in conditions], axis=0)
            stressed[m] = scores
            g = df[(df.arm == m) & df.condition.isin(conditions)]
            metrics.append(
                dict(
                    scope=name,
                    arm=m,
                    conditions=len(conditions),
                    clean_auc=clean[0],
                    auc=scores[0],
                    loss=clean[0] - scores[0],
                    accuracy=g.accuracy.mean(),
                    specificity=g.specificity.mean(),
                    sensitivity=g.sensitivity.mean(),
                    brier=g.brier.mean(),
                )
            )
        pairs = [("x", "a")]
        if name not in EXTRA:
            pairs += list(zip(BASE[1:], BASE[:-1], strict=True))
            pairs.extend(
                [
                    ("single_x", "a"),
                    ("x", "single_x"),
                    ("single_optimizer", "a"),
                    ("single_multiview", "single_optimizer"),
                    ("single_x", "single_multiview"),
                ]
            )
            if "omit_" + name in subset:
                pairs.extend([("omit_" + name, "a"), ("x", "omit_" + name)])
            if name == "all":
                pairs.extend([("x", "fold_mean"), ("x", "optimizer")])
        for high, low in pairs:
            delta = stressed[high] - stressed[low]
            gap = draws["clean", high] - draws["clean", low]
            for metric, values in [
                ("clean_gap", gap),
                ("stress_gap", delta),
                ("drop_reduction", delta - gap),
            ]:
                comparisons.append(
                    dict(scope=name, left=high, right=low, metric=metric, **interval(values))
                )
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def errors(d):
    """Count clean-correct transitions by class, keeping patient identifiers private."""
    ref = d[d.condition == "clean"].set_index(KEY)[["a", "x"]]
    rows = []
    for (seed, condition, y), group in d[d.condition != "clean"].groupby(
        ["seed", "condition", "y_true"]
    ):
        scores = group.set_index(KEY)[["a", "x"]]
        clean = ref.loc[scores.index]
        keep = ((clean >= 0.5) == y).all(axis=1)
        correct = (scores[keep] >= 0.5) == y
        rows.append(
            dict(
                seed=seed,
                condition=condition,
                y_true=y,
                n=len(group),
                clean_both_correct=int(keep.sum()),
                both_correct=int((correct.a & correct.x).sum()),
                only_x_correct=int((~correct.a & correct.x).sum()),
                only_a_correct=int((correct.a & ~correct.x).sum()),
                both_wrong=int((~correct.a & ~correct.x).sum()),
            )
        )
    return pd.DataFrame(rows)


def histories(folder):
    frames = []
    for r in pd.read_csv(folder / "fits.csv").itertuples():
        path = folder / r.omitted / f"seed_{r.seed}" / f"fold_{r.fold}" / "history.csv"
        require(hash_file(path) == r.history_sha256, "Unexpected history")
        frame = pd.read_csv(path)
        require(len(frame) == r.epochs, "Epoch count")
        frames.append(frame.assign(omitted=r.omitted, seed=r.seed, fold=r.fold))
    return pd.concat(frames, ignore_index=True)


def run(baseline, experiment, report, output, holdout=None, shifts=None):
    d = join_extra(original(baseline, experiment, report), holdout, shifts)
    validate(d)
    models = BASE + SINGLE + (OMIT if holdout else [])
    df, draws = measure(d, models)
    metrics, comparisons = summaries(df, draws, models)
    published = pd.read_csv(report / "intervals.csv")
    for row in comparisons.query("left=='x' and right=='a'").itertuples():
        if row.scope in EXTRA + ["without_jpeg"]:
            continue
        scope = "clean" if row.metric == "clean_gap" else row.scope
        metric = "drop_reduction" if row.metric == "drop_reduction" else "auc"
        ref = published[
            (published.scope == scope)
            & (published.contrast == "x - a")
            & (published.metric == metric)
        ]
        np.testing.assert_allclose(
            [row.estimate, row.lo, row.hi],
            ref[["estimate", "lo", "hi"]].to_numpy().ravel(),
            atol=1e-8,
            rtol=0,
        )
    output.mkdir(exist_ok=False, parents=True)
    for name, frame in [("splits", df), ("means", metrics), ("contrasts", comparisons)]:
        frame.to_csv(
            output / (name + ".csv"), index=False, float_format="%.12g", lineterminator="\n"
        )
    errors(d).to_csv(output / "errors.csv", index=False, lineterminator="\n")
    if holdout:
        histories(holdout).to_csv(output / "epochs.csv", index=False, lineterminator="\n")
    print("Complete", len(df), len(comparisons), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("baseline", "experiment", "report", "output", "holdout", "shifts"):
        p.add_argument("--" + k, required=k not in {"holdout", "shifts"}, type=Path)
    run(**vars(p.parse_args()))
