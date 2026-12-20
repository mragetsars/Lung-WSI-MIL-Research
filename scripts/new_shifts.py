"""Two fixed, post hoc pixel stress tests on the union of held-out slides."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

from lung_wsi_mil.experiments.artifacts import atomic_json, hash_file
from lung_wsi_mil.robustness.cache import (
    OFFICIAL_WEIGHTS_SHA256,
    ExperimentConfig,
    _load_encoder,
    configure_runtime,
)
from lung_wsi_mil.robustness.encoding import encode_rgb
from lung_wsi_mil.workflows.robust_ensemble import AMIL, predict

GAMMA = np.rint(255 * (np.arange(256) / 255) ** 1.5).astype(np.uint8)


def transform(images):
    dark = GAMMA[images]
    smear = np.stack(
        [np.asarray(Image.fromarray(a).filter(ImageFilter.BoxBlur((4, 0)))) for a in images]
    )
    return np.concatenate([dark, smear])


def load_slide(patches, slide, ref):
    src = patches / "slides" / slide / "augmentation/patch_views.h5"
    before = src.stat()
    if hash_file(src) != ref[0]:
        raise ValueError("RGB source hash mismatch")
    with h5py.File(src, "r") as f:
        np.testing.assert_array_equal(f["coords"][:], ref[1])
        images = f["images"][0]
    if before.st_mtime_ns != src.stat().st_mtime_ns or images.shape != (len(ref[1]), 512, 512, 3):
        raise ValueError("RGB input changed or inconsistent")
    return images


def heads(report, baseline, experiment, seed, device):
    table = pd.read_csv(report / "checkpoints.csv")
    selected = pd.read_csv(baseline / "test" / "predictions_all_seeds.csv")
    selected = selected[selected.seed == seed][["fold", "checkpoint_sha256"]].drop_duplicates()
    protocol = json.loads((experiment / "protocol.json").read_bytes())
    arms = {tuple(v): k for k, v in protocol["arms"].items()}
    arm = arms[4, 2.0]
    if Path(arm).name != arm or arm in {".", ".."}:
        raise ValueError("Invalid arm directory")
    models = []
    for base, records in [
        (baseline / "training", selected),
        (experiment / arm, table[table.seed == seed].sort_values("fold")),
    ]:
        for row in records.itertuples():
            src = base / f"seed_{seed}" / f"fold_{row.fold}" / "best.pt"
            if hash_file(src) != row.checkpoint_sha256:
                raise ValueError("Checkpoint changed")
            state = torch.load(src, map_location="cpu", weights_only=True)
            model = AMIL(attention_dim=128)
            model.load_state_dict(state["model_state"])
            models.append(model.to(device).eval())
    if len(models) != 6:
        raise ValueError("Incomplete checkpoint set")
    return models


@torch.inference_mode()
def run(baseline, experiment, report, patches, clean, weights, output):
    output.mkdir(exist_ok=False, parents=True)
    env = configure_runtime(ExperimentConfig(device="cuda", num_threads=4))
    prov = json.loads((report / "provenance.json").read_bytes())
    test = baseline / "test" / "predictions_all_seeds.csv"
    seal = test.with_name("complete.json")
    if hash_file(seal) != prov["reference"]["test"]["manifest_sha256"]:
        raise ValueError("Reference manifest changed")
    if (
        hash_file(test) != json.loads(seal.read_bytes())["files"][test.name]
        or hash_file(clean) != prov["features"]["sha256"]
        or hash_file(weights) != OFFICIAL_WEIGHTS_SHA256
    ):
        raise ValueError("Frozen inputs changed")
    df = pd.read_csv(test)[["seed", "patient_id", "slide_id", "y_true"]]
    slides = sorted(df.slide_id.unique())
    if len(slides) != 466 or len(df) != 699:
        raise ValueError("Unexpected test set")
    members = {s: heads(report, baseline, experiment, s, "cuda") for s in sorted(df.seed.unique())}
    encoder = _load_encoder(weights, "cuda")
    with h5py.File(clean, "r") as f:
        refs = {s: (f[s].attrs["source_sha256"], f[s]["coords"][:]) for s in slides}
    atomic_json(
        output / "plan.json",
        dict(
            environment=env,
            source=hash_file(Path(__file__)),
            conditions=["gamma_1.5", "horizontal_9px"],
            weights=OFFICIAL_WEIGHTS_SHA256,
            slides=len(slides),
        ),
    )
    print("Verified heads and encoder", flush=True)
    encoded = []
    with ThreadPoolExecutor(max_workers=1) as pool:

        def submit(i):
            return pool.submit(load_slide, patches, slides[i], refs[slides[i]])

        job = submit(0)
        for i, s in enumerate(slides):
            imgs = job.result()
            if i + 1 < len(slides):
                job = submit(i + 1)
            chunks = []
            for j in range(0, len(imgs), 12):
                batch = transform(imgs[j : j + 12])
                chunks.append(encode_rgb(encoder, batch, "cuda").reshape(2, -1, 1024))
            encoded.append(np.concatenate(chunks, axis=1))
            if i % 20 == 0:
                print("slides", i + 1, flush=True)
    bank = torch.tensor(np.concatenate(encoded, axis=1), device="cuda")
    lengths = np.array([v.shape[1] for v in encoded])
    index = {s: i for i, s in enumerate(slides)}
    rows = []
    for seed, frame in df.groupby("seed"):
        idx = np.array([index[s] for s in frame.slide_id])
        for i, name in enumerate(("gamma_1.5", "horizontal_9px")):
            scores = (
                torch.stack([predict(m, bank[i], lengths, idx)[0] for m in members[seed]])
                .sigmoid()
                .cpu()
                .numpy()
            )
            rows.append(frame.assign(condition=name, a=scores[0], x=scores[1:].mean(0)))
    pd.concat(rows).to_csv(output / "scores.csv", index=False, float_format="%.12g")
    atomic_json(
        output / "complete.json",
        dict(
            slides=len(slides),
            patches=int(lengths.sum()),
            sha256=hash_file(output / "scores.csv"),
            plan=hash_file(output / "plan.json"),
        ),
    )
    print("Complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("baseline", "experiment", "report", "patches", "clean", "weights", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    run(**vars(p.parse_args()))
