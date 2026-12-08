"""Build and validate single-condition feature sidecars bound to the clean cache."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from uuid import uuid4

import h5py
import numpy as np

from lung_wsi_mil.augmentation.storage import validate_augmented_hdf5
from lung_wsi_mil.experiments.artifacts import fingerprint, hash_file, run_lock
from lung_wsi_mil.experiments.config import ExperimentConfig
from lung_wsi_mil.experiments.inputs import load_metadata, validate_features
from lung_wsi_mil.experiments.reproducibility import configure_runtime
from lung_wsi_mil.features.hdf5_pipeline import _load_encoder
from lung_wsi_mil.features.kimianet import OFFICIAL_WEIGHTS_SHA256
from lung_wsi_mil.paths import PACKAGE_ROOT, PROJECT_ROOT
from lung_wsi_mil.robustness.conditions import CONDITIONS, SlidePerturbation
from lung_wsi_mil.robustness.encoding import encode_rgb

FORMAT_VERSION = 1


def extraction_code():
    paths = (
        "robustness/cache.py",
        "robustness/conditions.py",
        "robustness/encoding.py",
        "augmentation/storage.py",
        "augmentation/data_augmentations.py",
        "features/kimianet.py",
    )
    return {path: hash_file(PACKAGE_ROOT / path) for path in paths}


def _array_digest(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def validate_sidecar(path, features, feature_info, condition):
    """Match condition, identity, per-slide alignment, and actual cached bytes."""
    path = Path(path).resolve()
    before = path.stat()
    with h5py.File(features, "r") as clean, h5py.File(path, "r") as side:
        info = json.loads(side.attrs["identity"])
        if (
            info["version"] != FORMAT_VERSION
            or info["condition"] != condition
            or info["clean_sha256"] != feature_info["sha256"]
            or fingerprint(info) != side.attrs["fingerprint"]
            or set(side) != set(clean)
        ):
            raise ValueError(f"{path}: sidecar condition, provenance or slide coverage differs.")
        official = feature_info["official_provenance_verified"]
        if official and (
            info.get("weights_sha256") != OFFICIAL_WEIGHTS_SHA256
            or info.get("extraction_code") != extraction_code()
        ):
            raise ValueError(f"{path}: regenerate with the frozen Model X extraction code.")
        for slide, reference in clean.items():
            group = side[slide]
            coords = reference["coords"][:]
            stored = group["embeddings"]
            if (
                stored.shape != reference["embeddings"].shape[1:]
                or stored.dtype != np.float32
                or group.attrs["coords_sha256"] != _array_digest(coords)
            ):
                raise ValueError(f"{slide}: sidecar does not align with clean coordinates.")
            mask = SlidePerturbation(condition, slide, coords).mask
            digest = hashlib.sha256()
            for start in range(0, len(coords), 256):
                stop = start + 256
                values = stored[start:stop]
                if not np.isfinite(values).all():
                    raise ValueError(f"{slide}: nonfinite sidecar embeddings.")
                if official and not mask[start:stop].all():
                    untouched = ~mask[start:stop]
                    if not np.array_equal(
                        values[untouched], reference["embeddings"][0, start:stop][untouched]
                    ):
                        raise ValueError(f"{slide}: unperturbed patches changed.")
                digest.update(values.tobytes(order="C"))
            if digest.hexdigest() != group.attrs["embeddings_sha256"]:
                raise ValueError(f"{slide}: sidecar embedding checksum differs.")
    result = {"sha256": hash_file(path), "identity": info}
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError(f"{path}: sidecar changed during verification.")
    return {**result, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def sidecar_path(directory, condition):
    return Path(directory) / f"{condition}.h5"


def extract_sidecar(
    *,
    features,
    inventory,
    patch_root,
    weights,
    output,
    condition,
    batch_size=8,
    device="cpu",
    num_threads=4,
    reuse=False,
):
    """Stream Original pixels through KimiaNet, with one atomic file per condition."""
    if condition not in CONDITIONS or batch_size < 1:
        raise ValueError("Provide a supported condition and positive extraction batch size.")
    directory = Path(output).resolve()
    if directory.is_relative_to(PROJECT_ROOT) or PROJECT_ROOT.is_relative_to(directory):
        raise ValueError("Sidecar outputs must be outside the repository.")
    directory.mkdir(parents=True, exist_ok=True)
    path = sidecar_path(directory, condition)
    if path.exists() and not reuse:
        raise FileExistsError(path)
    metadata = load_metadata(inventory)
    feature_info = validate_features(
        features, metadata, inventory_sha256=metadata.attrs["source_sha256"]
    )
    if path.exists():
        return validate_sidecar(path, features, feature_info, condition)
    environment = configure_runtime(ExperimentConfig(device=device, num_threads=num_threads))
    if hash_file(weights) != OFFICIAL_WEIGHTS_SHA256:
        raise ValueError("Official KimiaNet weight checksum differs.")
    info = {
        "version": FORMAT_VERSION,
        "condition": condition,
        "clean_sha256": feature_info["sha256"],
        "weights_sha256": OFFICIAL_WEIGHTS_SHA256,
        "extraction_code": extraction_code(),
        "environment": environment,
        "image_versions": {
            name: importlib.metadata.version(name) for name in ("pillow", "scikit-image")
        },
        "batch_size": batch_size,
    }
    # Each condition can be rendered by an independent worker.
    lock_dir = directory / f".{condition}-lock"
    lock_dir.mkdir(exist_ok=True)
    stage = path.with_name(path.name + f".partial.{uuid4().hex}")
    with run_lock(lock_dir):
        if path.exists():
            if reuse:
                return validate_sidecar(path, features, feature_info, condition)
            raise FileExistsError(path)
        model = _load_encoder(weights, device)
        try:
            with h5py.File(features, "r") as clean, h5py.File(stage, "x") as target:
                target.attrs["identity"] = json.dumps(info, sort_keys=True)
                target.attrs["fingerprint"] = fingerprint(info)
                for slide, reference in clean.items():
                    source = patch_root / "slides" / slide / "augmentation/patch_views.h5"
                    before = source.stat()
                    if hash_file(source) != reference.attrs["source_sha256"]:
                        raise ValueError(
                            f"{slide}: RGB source differs from the clean feature cache."
                        )
                    validate_augmented_hdf5(source, expected={"slide_id": slide})
                    coords = reference["coords"][:]
                    transform = SlidePerturbation(condition, slide, coords)
                    group = target.create_group(slide)
                    group.attrs["coords_sha256"] = _array_digest(coords)
                    stored = group.create_dataset(
                        "embeddings",
                        shape=(len(coords), 1024),
                        dtype=np.float32,
                        chunks=(min(batch_size, len(coords)), 1024),
                        compression="lzf",
                    )
                    digest = hashlib.sha256()
                    with h5py.File(source, "r") as rgb:
                        if not np.array_equal(rgb["coords"][:], coords):
                            raise ValueError(
                                f"{slide}: RGB coordinates differ from the feature cache."
                            )
                        for start in range(0, len(coords), batch_size):
                            stop = min(start + batch_size, len(coords))
                            mask = transform.mask[start:stop]
                            values = reference["embeddings"][0, start:stop]
                            if mask.any():
                                indices = np.flatnonzero(mask) + start
                                images = np.stack(
                                    [
                                        transform.apply(image, int(index))
                                        for image, index in zip(
                                            rgb["images"][0, indices], indices, strict=True
                                        )
                                    ]
                                )
                                values[mask] = encode_rgb(model, images, device)
                            stored[start:stop] = values
                            digest.update(values.tobytes(order="C"))
                    after = source.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError(f"{slide}: RGB source changed while extracting.")
                    group.attrs["embeddings_sha256"] = digest.hexdigest()
                    print(
                        f"{condition} {slide}: {int(transform.mask.sum())}/{len(coords)}",
                        flush=True,
                    )
            if hash_file(features) != info["clean_sha256"]:
                raise ValueError("Clean feature input changed during extraction.")
            verified = validate_sidecar(stage, features, feature_info, condition)
            os.replace(stage, path)
            return verified
        finally:
            stage.unlink(missing_ok=True)


def training_sidecars(directory, features, feature_info):
    from lung_wsi_mil.robustness.conditions import TRAIN_CONDITIONS

    if directory is None:
        raise ValueError("Provide --robustness-cache with both Model X training conditions.")
    paths = {name: sidecar_path(directory, name).resolve() for name in TRAIN_CONDITIONS}
    return {
        name: (path, validate_sidecar(path, features, feature_info, name))
        for name, path in paths.items()
    }
