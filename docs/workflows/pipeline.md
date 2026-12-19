# Run Model X

## Environment

Use a Python 3.12 environment and the [pinned packages](../../requirements/) in an editable checkout. The [setup guide](../../README.md#setup--usage) covers CPU installation. For CUDA or Windows, follow the [environment notes](amil-validation.md#environment). Install the matching torch and torchvision wheels before installing `.[dev]`.

## Prepare inputs

Keep source images, feature caches, pretrained weights and outputs in authorized storage outside the checkout. The example uses Bash paths. Substitute local paths consistently.

1. Match the slide identities in the [inventory](../../metadata/dataset_inventory.csv). If starting from raw slides, follow the [full dataset workflow](full-dataset.md) to create `/data/patches/slides/<slide_id>/augmentation/patch_views.h5`.
2. Obtain [official KimiaNet weights](amil-validation.md#genuine-kimianet-weights). Use an existing verified HDF5 or run the extraction command below once. Omitting `--selection` requests the full inventory.
3. Validate the features and [patient partitions](../../splits/) against [the training configuration](../../configs/amil-noaug.json). For X, [prepare all 12 condition files](../research/protocol.md#prepare-the-cache) before training.

```bash
lung-wsi-extract --patch-root /data/patches --inventory metadata/dataset_inventory.csv \
  --weights /data/weights/KimiaNetPyTorchWeights.pth --output /data/full-kimianet.h5 \
  --batch-size 8 --device cuda
lung-wsi-experiment validate --features /data/full-kimianet.h5 \
  --inventory metadata/dataset_inventory.csv --splits splits --config configs/amil-noaug.json
```

## Train and test

Choose an unused output path. The command verifies all 12 caches, trains the paired reference, fits 25 X heads and scores the same conditions with X and A.

```bash
lung-wsi-model-x --features /data/full-kimianet.h5 --cache /data/conditions \
  --device cuda --output /runs/model-x
```

With a compatible sealed training directory from this checkout, supply `--training` in place of `--features` and omit `--device`. The stored training metadata fixes the device.

```bash
lung-wsi-model-x --training /runs/model-x-training --cache /data/conditions --output /runs/scored-x
```

## Read the outputs

The sibling folder `model-x-training/` holds the paired reference training. The final output contains `x/seed_*/fold_*/best.pt` and `history.csv`, `checkpoints.csv`, per-condition attention, `protocol.json`, `predictions.csv`, `metrics.csv` and `complete.json`. The two score columns are `a` and `x`.

The [final report](../results/README.md) links the aggregate tables. For source-bound replay, use the [recorded execution](../research/protocol.md#recorded-execution) and matching environment. Reusing an incompatible training folder will fail the fingerprint checks.
