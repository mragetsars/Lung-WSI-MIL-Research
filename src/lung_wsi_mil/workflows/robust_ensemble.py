"""Train matched AMIL controls and a four-view robust ensemble on frozen splits."""

import argparse
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from lung_wsi_mil.experiments.artifacts import (
    atomic_checkpoint,
    atomic_csv,
    atomic_json,
    fingerprint,
    hash_file,
    seal_stage,
)
from lung_wsi_mil.experiments.pipeline import _validate_output, load_frozen_run
from lung_wsi_mil.experiments.reproducibility import derived_seed, seed_everything
from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.robustness.cache import sidecar_path, validate_sidecar
from lung_wsi_mil.robustness.conditions import CONDITIONS
from lung_wsi_mil.robustness.evaluate import _model

VIEWS = ("clean", "stain-2", "defocus-1", "jpeg-2")
ARMS = {"clean_control": (1, 0.0), "views_control": (4, 0.0), "x2": (4, 2.0)}
BATCH = 16
LEARNING_RATE = 0.0006


def masked_amil(model, features, mask):
    """Vectorize the existing AMIL head without including padded patches."""
    scores = model.attention_score(model.attention_hidden(features)).squeeze(-1)
    weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    pooled = (weights.unsqueeze(-2) @ features).squeeze(-2)
    return model.classifier[0](pooled).squeeze(-1), weights


def paired_loss(logits, labels, strength):
    """Half the supervision goes to clean slides. JS ties Bernoulli predictions."""
    losses = F.binary_cross_entropy_with_logits(
        logits, labels[:, None].expand_as(logits), reduction="none"
    )
    if logits.size(1) == 1:
        return losses.mean()
    supervised = (losses[:, 0].mean() + losses[:, 1:].mean()) / 2
    if not strength:
        return supervised
    log_probs = F.log_softmax(torch.stack((torch.zeros_like(logits), logits), -1), -1)
    probs = log_probs.exp()
    log_mixture = probs.mean(dim=1, keepdim=True).clamp_min(1e-12).log()
    js = (probs * (log_probs - log_mixture)).sum(-1).mean()
    return supervised + strength * js


def read_bags(path, ids, original, device):
    with h5py.File(path, "r") as source:
        values = [source[s]["embeddings"][0 if original else slice(None)] for s in ids]
    return torch.as_tensor(np.concatenate(values), device=device), np.array(list(map(len, values)))


def batches(indices, lengths, device):
    # A flat resident patch bank avoids repeated HDF5 reads and global padding.
    offsets = np.cumsum(lengths) - lengths
    for start in range(0, len(indices), BATCH):
        idx = indices[start : start + BATCH]
        columns = np.arange(lengths[idx].max())
        mask = columns < lengths[idx, None]
        lookup = np.where(mask, offsets[idx, None] + columns, 0)
        yield idx, torch.as_tensor(lookup, device=device), torch.as_tensor(mask, device=device)


def predict(model, bank, lengths, indices):
    """Return scores and compact attention vectors in requested slide order."""
    scores, weights = [], []
    for _, lookup, mask in batches(indices, lengths, bank.device):
        logits, attention = masked_amil(model, bank[lookup], mask)
        scores.append(logits)
        weights.append(attention[mask])
    return torch.cat(scores), torch.cat(weights)


def fit(bank, lengths, train, val, labels, cfg, seed, fold, arm, directory, identity):
    seed_everything(derived_seed(seed, fold, 817))
    generator = np.random.default_rng(derived_seed(seed, fold, 818))
    model = AMIL(attention_dim=cfg.attention_dim).to(bank.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=cfg.weight_decay
    )
    views, strength = ARMS[arm]
    history, best, best_key = [], None, None
    target = labels[val].cpu().numpy()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = torch.zeros((), device=bank.device)
        for idx, lookup, mask in batches(generator.permutation(train), lengths, bank.device):
            features = bank[:views, lookup].transpose(0, 1)
            logits, _ = masked_amil(model, features, mask[:, None, :])
            loss = paired_loss(logits, labels[idx], strength)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            validation = predict(model, bank[0], lengths, val)[0]
            val_loss = F.binary_cross_entropy_with_logits(validation, labels[val]).item()
            auc = float(roc_auc_score(target, validation.cpu().numpy()))
        history.append(
            dict(epoch=epoch, loss=total.item() / len(train), val_auc=auc, val_loss=val_loss)
        )
        if best_key is None or (auc, -val_loss) > best_key:
            best_key = auc, -val_loss
            best = dict(
                schema_version=1,
                run_fingerprint=identity,
                seed=seed,
                fold=fold,
                arm=arm,
                epoch=epoch,
                val_auc=auc,
                val_loss=val_loss,
                model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
        if epoch - best["epoch"] >= cfg.patience:
            break
    if not np.isfinite([list(r.values()) for r in history]).all():
        raise ValueError("Non-finite training history")
    directory.mkdir(parents=True, exist_ok=False)
    atomic_checkpoint(directory / "best.pt", best)
    atomic_csv(directory / "history.csv", history)
    model.load_state_dict(best["model_state"])
    return model.eval(), {k: v for k, v in best.items() if k != "model_state"}


def attention_stats(weights, clean_weights, lengths):
    rows = []
    for current, original in zip(
        np.split(weights, np.cumsum(lengths)[:-1]),
        np.split(clean_weights, np.cumsum(lengths)[:-1]),
        strict=True,
    ):
        k = min(10, len(current))
        indices = np.argsort(-current, kind="stable")[:k]
        overlap = len(set(indices) & set(np.argsort(-original, kind="stable")[:k])) / k
        rows.append((float(abs(current - original).sum() / 2), overlap))
    return np.array(rows)


@torch.inference_mode()
def evaluate(models, selected, bank, lengths, indices, clean, seed, condition, frame, output):
    result = frame[["slide_id", "patient_id", "label"]].rename(columns={"label": "y_true"}).copy()
    result["seed"], result["condition"], result["patches"] = seed, condition, lengths[indices]
    for arm, members in models.items():
        start = perf_counter()
        predictions, attention = zip(
            *(predict(model, bank, lengths, indices) for model in members), strict=True
        )
        scores = torch.stack(predictions).sigmoid().cpu().numpy()
        weights = torch.stack(attention).mean(0).cpu().numpy()
        result[arm] = scores.mean(0)
        result[arm + "_ms"] = (perf_counter() - start) * 1000 / len(indices)
        if arm in selected:
            result[arm + "_single"] = scores[selected[arm] - 1]
        if condition == "clean":
            clean[arm] = weights
        stats = attention_stats(weights, clean[arm], lengths[indices])
        result[arm + "_tv"], result[arm + "_top10"] = stats.T
        if arm in ("a5", "x2"):
            np.savez_compressed(
                output / f"{arm}-{condition}.npz",
                attention=weights,
                slide_id=frame.slide_id.to_numpy(dtype=str),
                lengths=lengths[indices],
            )
    return result


def run(baseline, cache, output):
    started = perf_counter()
    root, features, cfg, manifest, summary, parts, info = load_frozen_run(baseline)
    output = output.resolve()
    _validate_output(output, features)
    if cfg.augmentation_enabled or cfg.robustness_weight is not None:
        raise ValueError("Provide the original-only A run.")
    output.mkdir(parents=True, exist_ok=False)
    ids = sorted(
        set(parts[cfg.seeds[0]]["test"].slide_id) | set(parts[cfg.seeds[0]]["train_cv"].slide_id)
    )
    index = {s: i for i, s in enumerate(ids)}

    def positions(frame):
        return np.array([index[s] for s in frame.slide_id])

    audit = {}
    for key in CONDITIONS:
        audit[key] = validate_sidecar(sidecar_path(cache, key), features, info, key)["sha256"]
    protocol = dict(
        source=hash_file(Path(__file__)),
        baseline=manifest["fingerprint"],
        sidecars=audit,
        views=VIEWS,
        arms=ARMS,
        learning_rate=LEARNING_RATE,
        batch=BATCH,
        threshold=0.5,
        validation="clean AUROC then BCE",
        seeds=list(cfg.seeds),
        folds=cfg.folds,
        max_epochs=cfg.epochs,
        patience=cfg.patience,
        weight_decay=cfg.weight_decay,
    )
    identity = fingerprint(protocol)
    atomic_json(output / "protocol.json", protocol)
    print("Validated clean features and 12 aligned sidecars", flush=True)
    original, lengths = read_bags(features, ids, True, cfg.device)
    bank = torch.stack(
        [original]
        + [read_bags(sidecar_path(cache, k), ids, False, cfg.device)[0] for k in VIEWS[1:]]
    )
    fitted, metadata = {}, []
    for seed in cfg.seeds:
        frames = parts[seed]
        labels = torch.full((len(ids),), torch.nan, device=cfg.device)
        models = {arm: [] for arm in ARMS}
        for fold in range(1, cfg.folds + 1):
            train, val = frames[f"fold_{fold}_train"], frames[f"fold_{fold}_val"]
            for subset in (train, val):
                labels[positions(subset)] = torch.tensor(
                    subset.label.to_numpy(), device=cfg.device, dtype=torch.float32
                )
            if labels[positions(frames["test"])].isfinite().any():
                raise ValueError("Test slide entered development")
            for arm in ARMS:
                directory = output / arm / f"seed_{seed}" / f"fold_{fold}"
                model, record = fit(
                    bank,
                    lengths,
                    positions(train),
                    positions(val),
                    labels,
                    cfg,
                    seed,
                    fold,
                    arm,
                    directory,
                    identity,
                )
                metadata.append(record)
                models[arm].append(model)
            print(
                f"seed {seed} fold {fold} finished in {perf_counter() - started:.1f}s", flush=True
            )
        fitted[seed] = models
    atomic_csv(output / "checkpoints.csv", metadata)
    del bank
    rows = []
    for seed in cfg.seeds:
        models = fitted[seed]
        ref = next(r for r in summary["seeds"] if r["seed"] == seed)
        models["a5"] = [
            _model(root, cfg, manifest, seed, r["fold"], r["checkpoint_sha256"])
            for r in sorted(ref["folds"], key=lambda z: z["fold"])
        ]
        selected = {"a5": ref["selected_fold"]}
        for arm in ARMS:
            records = [r for r in metadata if r["arm"] == arm and r["seed"] == seed]
            selected[arm] = min(records, key=lambda r: (-r["val_auc"], r["val_loss"], r["fold"]))[
                "fold"
            ]
        frame = parts[seed]["test"]
        indices = positions(frame)
        clean = {}
        directory = output / "attention" / f"seed_{seed}"
        directory.mkdir(parents=True)
        for condition in ("clean", *CONDITIONS):
            bag = (
                original
                if condition == "clean"
                else read_bags(sidecar_path(cache, condition), ids, False, cfg.device)[0]
            )
            rows.append(
                evaluate(
                    models,
                    selected,
                    bag,
                    lengths,
                    indices,
                    clean,
                    seed,
                    condition,
                    frame,
                    directory,
                )
            )
        print(f"tested seed {seed}", flush=True)
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False, float_format="%.12g")
    results = []
    for (seed, condition), group in predictions.groupby(["seed", "condition"]):
        for arm in [*ARMS, "a5"]:
            for name in (arm, arm + "_single"):
                p = group[name].to_numpy()
                y = group.y_true.to_numpy()
                results.append(
                    dict(
                        seed=int(seed),
                        condition=condition,
                        arm=name,
                        auroc=roc_auc_score(y, p),
                        accuracy=((p >= 0.5) == y).mean(),
                        brier=np.mean((p - y) ** 2),
                    )
                )
    atomic_csv(output / "metrics.csv", results)
    seal_stage(
        output,
        run_fingerprint=identity,
        details=dict(fits=len(metadata), rows=len(predictions), seconds=perf_counter() - started),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "cache", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
