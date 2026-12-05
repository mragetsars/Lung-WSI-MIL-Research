from dataclasses import replace
from unittest.mock import patch

import h5py
import pytest
import torch
from torch.optim import Adam

from lung_wsi_mil.data.mil_dataloader import create_mil_dataloader
from lung_wsi_mil.data.mil_hdf5_dataset import MILHDF5Dataset
from lung_wsi_mil.experiments.config import ExperimentConfig
from lung_wsi_mil.experiments.reproducibility import derived_seed, seed_everything
from lung_wsi_mil.mil.amil import AMIL
from lung_wsi_mil.mil.bag_utils import remove_padding
from lung_wsi_mil.mil.training import train_batch
from lung_wsi_mil.paths import PROJECT_ROOT


def test_reference_and_baseline_configs_differ_only_in_augmentation():
    reference = ExperimentConfig.from_json(PROJECT_ROOT / "configs/amil-reference.json")
    baseline = ExperimentConfig.from_json(PROJECT_ROOT / "configs/amil-noaug.json")
    assert reference.augmentation_enabled is True
    assert baseline.augmentation_enabled is False
    assert reference.dropout_rate == baseline.dropout_rate == 0.0
    assert baseline == replace(reference, augmentation_enabled=False)
    with pytest.raises(ValueError, match="augmentation_enabled must be a boolean"):
        replace(baseline, augmentation_enabled="false")


def test_original_only_hdf5_selection_and_unscaled_loss(tmp_path, monkeypatch):
    path = tmp_path / "views.h5"
    originals = []
    with h5py.File(path, "w") as file:
        for label, patches in enumerate((2, 3)):
            group = file.create_group(f"slide-{label}")
            original = torch.full((patches, 1024), (2 * label - 1) / 16)
            originals.append(original)
            group["embeddings"] = torch.stack((original, original + 1, original + 2)).numpy()
            group["coords"] = torch.arange(patches * 2).reshape(patches, 2).numpy()
            group["label"] = label
            group["case_id"] = f"patient-{label}"

    reads = []
    read = h5py.Dataset.__getitem__

    def track_reads(dataset, key):
        if dataset.name.endswith("/embeddings"):
            reads.append(key)
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track_reads)
    dataset = MILHDF5Dataset(path, original_only=True)
    batch = next(iter(create_mil_dataloader(dataset, 2, view_indices=(0,))))
    assert reads == [slice(0, 1), slice(0, 1)]
    assert batch[0].shape == (2, 3, 1024)
    assert not batch[5].any()
    for padded_bag, original in zip(batch[0], originals, strict=True):
        assert torch.equal(remove_padding(padded_bag), original)
    with pytest.raises(ValueError, match="must contain Original, Aug1, and Aug2"):
        next(iter(create_mil_dataloader(dataset, 2)))

    seed_everything(derived_seed(2, 1))
    model = AMIL()
    optimizer = Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    with torch.no_grad():
        probabilities = torch.cat([model(original)[0] for original in originals]).flatten()
        expected = -torch.stack((torch.log1p(-probabilities[0]), probabilities[1].log())).mean()
    initial = model.classifier[0].weight.detach().clone()
    with patch.object(optimizer, "step", wraps=optimizer.step) as step:
        result = train_batch(model, optimizer, batch)
        step.assert_called_once()
    assert result == {"loss": pytest.approx(expected.item()), "num_bags": 2, "num_slides": 2}
    assert not torch.equal(initial, model.classifier[0].weight)


@pytest.mark.parametrize(
    "rate",
    [-0.01, 1.0, float("nan"), float("inf"), True, "0.2"],
)
def test_experiment_config_rejects_invalid_dropout_rates(rate):
    with pytest.raises(ValueError, match="dropout_rate"):
        replace(ExperimentConfig(), dropout_rate=rate)
