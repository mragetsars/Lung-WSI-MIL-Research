"""Paired clean and degraded views with a consistency penalty on slide scores."""

import h5py
import torch

from lung_wsi_mil.data.mil_hdf5_dataset import MILHDF5Dataset
from lung_wsi_mil.robustness.conditions import TRAIN_CONDITIONS


class PairedTrainingDataset(MILHDF5Dataset):
    """Return one clean and two aligned degraded bags for each training slide."""

    def __init__(self, features, sidecar_paths):
        super().__init__(features, original_only=True)
        self.sidecar_paths = tuple(sidecar_paths[name] for name in TRAIN_CONDITIONS)

    def __getitem__(self, index):
        clean, coords, label, slide_id, patient = super().__getitem__(index)
        views = [clean[0]]
        for path in self.sidecar_paths:
            with h5py.File(path, "r") as file:
                views.append(torch.from_numpy(file[slide_id]["embeddings"][:]))
        return torch.stack(views), coords, label, slide_id, patient


def paired_probability_penalty(probabilities, slide_ids, augmented):
    """Match views in sample order and distill detached clean probabilities."""
    count = 1 + len(TRAIN_CONDITIONS)
    if len(slide_ids) % count or augmented.tolist() != (
        [False, True, True] * (len(slide_ids) // count)
    ):
        raise ValueError("Expected Original, stain, defocus in each paired training sample.")
    if any(
        len(set(slide_ids[start : start + count])) != 1 for start in range(0, len(slide_ids), count)
    ):
        raise ValueError("Each consistency group must describe one slide.")
    grouped = probabilities.reshape(-1, count)
    return (grouped[:, 1:] - grouped[:, :1].detach()).square().mean()
