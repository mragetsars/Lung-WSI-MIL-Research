"""Cross-fit a probability calibrator and referral policy for frozen AMIL folds."""

import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from lung_wsi_mil.evaluation.selective import fit_uncertainty_policy, risk_coverage_curve
from lung_wsi_mil.experiments.artifacts import (
    atomic_csv,
    atomic_json,
    fingerprint,
    hash_file,
    load_checkpoint,
    seal_stage,
)
from lung_wsi_mil.experiments.pipeline import _validate_output, load_frozen_run
from lung_wsi_mil.experiments.reproducibility import derived_seed, seed_everything
from lung_wsi_mil.mil.amil import AMIL

RIDGE = 0.005
TARGETS = (0.7, 0.8, 0.9)


def log_odds(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def calibrate(p, coefficients):
    z = coefficients[0] * log_odds(p) + coefficients[1]
    return np.exp(-np.logaddexp(0, -z))


def fit_calibrator(p, y):
    """Minimize Bernoulli NLL with shrinkage toward identity, using OOF slides."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if (
        p.ndim != 1
        or p.shape != y.shape
        or set(y) != {0, 1}
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Both classes and aligned finite probabilities are required.")
    design = np.column_stack([log_odds(p), np.ones_like(p)])
    prior = np.array([1.0, 0.0])

    def objective(w):
        logits = design @ w
        return np.mean(np.logaddexp(0, logits) - y * logits) + RIDGE * np.sum((w - prior) ** 2) / 2

    w = prior.copy()
    for _ in range(50):
        q = calibrate(p, w)
        gradient = design.T @ (q - y) / len(y) + RIDGE * (w - prior)
        hessian = (design.T * (q * (1 - q))) @ design / len(y) + RIDGE * np.eye(2)
        direction = np.linalg.solve(hessian, gradient)
        if np.linalg.norm(direction) < 1e-9:
            break
        for step in (0.5**i for i in range(30)):
            candidate = w - step * direction
            if candidate[0] > 0 and objective(candidate) < objective(w):
                w = candidate
                break
        else:
            break
    return w.tolist()


@torch.inference_mode()
def sample(model, bag, count):
    """One deterministic pass plus independent dropout masks over the pass axis."""
    if count < 2:
        raise ValueError("At least two draws are required.")
    model.eval()
    deterministic = model(bag)[0].item()
    dropout = [module for module in model.modules() if isinstance(module, torch.nn.Dropout)]
    for layer in dropout:
        layer.train()
    try:
        repeated = bag.unsqueeze(0).expand(count, -1, -1)
        scores = model.attention_score(model.attention_hidden(repeated)).squeeze(-1)
        weights = torch.softmax(scores, -1)
        logits = model.classifier[0](model.patch_dropout(repeated)).squeeze(-1)
        probabilities = (weights * logits).sum(-1).sigmoid()
        return (
            deterministic,
            probabilities.cpu().numpy(),
            weights.cpu().numpy(),
            logits.sigmoid().cpu().numpy(),
        )
    finally:
        model.eval()


def decompose(draws):
    """Population variance across masks plus variance of fold means."""
    draws = np.asarray(draws, dtype=float)
    return draws.var(axis=1).mean(axis=0), draws.mean(axis=1).var(axis=0)


def load_members(root, manifest, cfg, selection):
    members = []
    for row in sorted(selection["folds"], key=lambda r: r["fold"]):
        fold = row["fold"]
        path = root / "training" / f"seed_{selection['seed']}" / f"fold_{fold}" / "best.pt"
        if hash_file(path) != row["checkpoint_sha256"]:
            raise ValueError("Fold hash differs from training.")
        state = load_checkpoint(
            path, run_fingerprint=manifest["fingerprint"], seed=selection["seed"], fold=fold
        )
        model = AMIL(
            attention_dim=cfg.attention_dim, dropout_rate=cfg.dropout_rate, threshold=cfg.threshold
        )
        model.load_state_dict(state["model_state"])
        members.append(model.to(cfg.device).eval())
    return members


def fit_oof(members, frames, features, cfg, seed):
    rows = []
    for fold, model in enumerate(members, 1):
        seed_everything(derived_seed(seed, fold, 1201))
        for row in frames[f"fold_{fold}_val"].itertuples():
            bag = torch.from_numpy(features[row.slide_id]["embeddings"][0]).to(cfg.device)
            det, draws, _, _ = sample(model, bag, cfg.mc_samples)
            rows.append(
                dict(
                    slide_id=row.slide_id,
                    patient_id=row.patient_id,
                    y_true=row.label,
                    fold=fold,
                    det=det,
                    mc=float(draws.mean(dtype=float)),
                    variance=float(draws.var(dtype=float)),
                )
            )
    frame = pd.DataFrame(rows)
    if (
        set(frame.patient_id) & set(frames["test"].patient_id)
        or frame.slide_id.duplicated().any()
        or set(frame.slide_id) != set(frames["train_cv"].slide_id)
    ):
        raise ValueError("OOF slides must partition development and exclude test patients.")
    coeff = fit_calibrator(frame.mc, frame.y_true)
    frame["calibrated"] = calibrate(frame.mc, coeff)
    policies = {
        key: {
            str(t): fit_uncertainty_policy(entropy(frame[key]), target_coverage=t) for t in TARGETS
        }
        for key in ("det", "mc", "calibrated")
    }
    return frame, dict(coefficients=coeff, policies=policies)


def evaluate(members, frame, features, cfg, seed, policy, directory, selected):
    seed_everything(derived_seed(seed, 0, 1202))
    predictions, raw = [], []
    directory.mkdir(parents=True, exist_ok=True)
    for row in frame.itertuples():
        slide = features[row.slide_id]
        bag = torch.from_numpy(slide["embeddings"][0]).to(cfg.device)
        started = perf_counter()
        det, draws, weights, patches = zip(
            *(sample(m, bag, cfg.mc_samples) for m in members), strict=True
        )
        elapsed = 1000 * (perf_counter() - started)
        draws = np.array(draws, dtype=float)
        within, between = decompose(draws)
        patch_within, patch_between = decompose(patches)
        p = draws.mean()
        calibrated = float(calibrate(p, policy["coefficients"]))
        item = dict(
            seed=seed,
            slide_id=row.slide_id,
            patient_id=row.patient_id,
            y_true=row.label,
            det5=float(np.mean(det)),
            mc5=p,
            y2=calibrated,
            det_single=det[selected - 1],
            mc_single=draws[selected - 1].mean(),
            entropy=float(entropy(calibrated)),
            within=within,
            between=between,
            variance=within + between,
            disagreement=entropy(p) - entropy(draws).mean(),
            elapsed_ms=elapsed,
            patches=len(bag),
        )
        for key, source in (("det5", "det"), ("mc5", "mc"), ("y2", "calibrated")):
            for t, rule in policy["policies"][source].items():
                item[f"{key}_accept_{t}"] = bool(entropy(item[key]) <= rule["acceptance_threshold"])
        for count in sorted({min(cfg.mc_samples, k) for k in (5, 10, 20, cfg.mc_samples)}):
            item[f"mc5_t{count}"] = draws[:, :count].mean()
        predictions.append(item)
        raw.append(draws)
        np.savez_compressed(
            directory / f"{row.slide_id}.npz",
            coords=slide["coords"][:],
            mean_attention=np.mean(weights, axis=(0, 1)),
            patch_score=np.mean(patches, axis=(0, 1)),
            patch_within=patch_within,
            patch_between=patch_between,
        )
    np.savez_compressed(
        directory.parent / "passes.npz", draws=raw, slide_id=frame.slide_id.to_numpy(dtype=str)
    )
    return pd.DataFrame(predictions)


def run(run_dir, output):
    started = perf_counter()
    root, path, cfg, manifest, summary, parts, _ = load_frozen_run(run_dir)
    output = output.resolve()
    _validate_output(output, path)
    if cfg.augmentation_enabled or cfg.dropout_rate <= 0 or cfg.mc_samples < 2:
        raise ValueError("An original-view MC Dropout training run is required.")
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        source=hash_file(Path(__file__)),
        parent=manifest["fingerprint"],
        seeds=list(cfg.seeds),
        folds=cfg.folds,
        dropout=cfg.dropout_rate,
        passes=cfg.mc_samples,
        threshold=0.5,
        ridge=RIDGE,
        targets=TARGETS,
        fit="one validation prediction per development slide",
    )
    identity = fingerprint(protocol)
    atomic_json(output / "protocol.json", protocol)
    scores, policies, models = [], {}, {}
    with h5py.File(path, "r") as features:
        for selection in summary["seeds"]:
            seed = selection["seed"]
            models[seed] = load_members(root, manifest, cfg, selection)
            frame, policy = fit_oof(models[seed], parts[seed], features, cfg, seed)
            directory = output / f"seed_{seed}"
            atomic_json(directory / "policy.json", policy)
            frame.to_csv(directory / "validation.csv", index=False)
            policies[seed] = policy
            print(
                f"seed {seed}: froze calibrator and thresholds on {len(frame)} OOF slides",
                flush=True,
            )
        for selection in summary["seeds"]:
            seed = selection["seed"]
            directory = output / f"seed_{seed}"
            scores.append(
                evaluate(
                    models[seed],
                    parts[seed]["test"],
                    features,
                    cfg,
                    seed,
                    policies[seed],
                    directory / "patches",
                    selection["selected_fold"],
                )
            )
            print(f"tested seed {seed}", flush=True)
    data = pd.concat(scores, ignore_index=True)
    data.to_csv(output / "predictions.csv", index=False, float_format="%.12g")
    results = []
    for seed, frame in data.groupby("seed"):
        for arm in ("det_single", "mc_single", "det5", "mc5", "y2"):
            y, p = frame.y_true.to_numpy(), frame[arm].to_numpy()
            curve = risk_coverage_curve(y, p, entropy(p))
            atomic_json(output / f"seed_{seed}" / f"risk_{arm}.json", curve)
            results.append(
                dict(
                    seed=int(seed),
                    arm=arm,
                    auroc=roc_auc_score(y, p),
                    accuracy=((p >= 0.5) == y).mean(),
                    brier=np.mean((p - y) ** 2),
                    aurc=curve["aurc"],
                )
            )
    atomic_csv(output / "metrics.csv", results)
    seal_stage(
        output,
        run_fingerprint=identity,
        details=dict(rows=len(data), seconds=perf_counter() - started),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
