"""Repeat the final training recipe with one perturbation family omitted."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lung_wsi_mil.workflows import robust_ensemble as x


def prepare(baseline, cache, report):
    root, features, cfg, manifest, summary, parts, info = x.load_frozen_run(baseline)
    expected = json.loads((report / "provenance.json").read_bytes())
    if (
        manifest["fingerprint"] != expected["reference"]["fingerprint"]
        or info["sha256"] != expected["features"]["sha256"]
    ):
        raise ValueError("Wrong baseline or clean features")
    ids = sorted(
        set(parts[cfg.seeds[0]]["test"].slide_id) | set(parts[cfg.seeds[0]]["train_cv"].slide_id)
    )
    protocol = expected["evaluation"]["protocol"]
    for key in x.CONDITIONS:
        verified = x.validate_sidecar(x.sidecar_path(cache, key), features, info, key)
        if verified["sha256"] != protocol["sidecars"][key]:
            raise ValueError(key)
    print("Verified baseline and 12 sidecars", flush=True)
    return ids, features, cfg, parts, protocol


def run(baseline, cache, report, output):
    ids, features, cfg, parts, protocol = prepare(baseline, cache, report)
    output.mkdir(parents=True, exist_ok=False)
    index = {s: i for i, s in enumerate(ids)}

    def pos(frame):
        return np.array([index[s] for s in frame.slide_id])

    clean, lengths = x.read_bags(features, ids, True, cfg.device)

    def read(key):
        bank, sizes = x.read_bags(x.sidecar_path(cache, key), ids, False, cfg.device)
        if not np.array_equal(sizes, lengths):
            raise ValueError("Misaligned bags")
        return bank

    data = {k: read(k) for k in x.VIEWS[1:]}
    specs = dict(
        parent=protocol,
        source=x.hash_file(Path(__file__)),
        fit_source=x.hash_file(Path(x.__file__)),
        omitted=["jpeg", "stain", "defocus"],
    )
    x.atomic_json(output / "design.json", specs)
    records = []
    fitted = {}
    for family in specs["omitted"]:
        views = [k for k in data if not k.startswith(family + "-")]
        bank = torch.stack([clean] + [data[k] for k in views])
        identity = x.fingerprint(dict(specs=specs, views=views))
        for seed in cfg.seeds:
            frames = parts[seed]
            members = []
            for fold in range(1, cfg.folds + 1):
                train, val = frames[f"fold_{fold}_train"], frames[f"fold_{fold}_val"]
                labels = torch.full((len(ids),), torch.nan, device=cfg.device)
                for frame in (train, val):
                    labels[pos(frame)] = torch.tensor(
                        frame.label.to_numpy(), device=cfg.device, dtype=torch.float32
                    )
                if labels[pos(frames["test"])].isfinite().any():
                    raise ValueError("Test observation used in training")
                folder = output / family / f"seed_{seed}" / f"fold_{fold}"
                model, record = x.fit(
                    bank, lengths, pos(train), pos(val), labels, cfg, seed, fold, folder, identity
                )
                members.append(model)
                records.append(
                    dict(
                        omitted=family,
                        seed=seed,
                        fold=fold,
                        epochs=len(pd.read_csv(folder / "history.csv")),
                        best_epoch=record["epoch"],
                        val_auc=record["val_auc"],
                        val_loss=record["val_loss"],
                        checkpoint_sha256=x.hash_file(folder / "best.pt"),
                        history_sha256=x.hash_file(folder / "history.csv"),
                    )
                )
            fitted[family, seed] = members
            print(family, seed, len(records), flush=True)
        del bank
    x.atomic_csv(output / "fits.csv", records)
    rows = []
    with torch.inference_mode():
        for key in ("clean", *x.CONDITIONS):
            bag = clean if key == "clean" else read(key)
            for seed in cfg.seeds:
                frame = parts[seed]["test"]
                result = (
                    frame[["slide_id", "patient_id", "label"]]
                    .rename(columns={"label": "y_true"})
                    .copy()
                )
                result["seed"], result["condition"] = seed, key
                for family in specs["omitted"]:
                    logits = [
                        x.predict(m, bag, lengths, pos(frame))[0] for m in fitted[family, seed]
                    ]
                    result["omit_" + family] = torch.stack(logits).sigmoid().cpu().numpy().mean(0)
                rows.append(result)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(output / "scores.csv", index=False, float_format="%.12g")
    x.seal_stage(
        output,
        run_fingerprint=x.fingerprint(specs),
        details=dict(rows=len(frame), fits=len(records)),
    )
    print("Complete", len(frame), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "cache", "output", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
