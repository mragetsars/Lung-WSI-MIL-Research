# Run Model Y

## Environment

Use a Python 3.12 environment and the [pinned packages](../../requirements/) in an editable checkout. The [setup guide](../../README.md#setup--usage) covers CPU installation. For CUDA or Windows, follow the [environment notes](amil-validation.md#environment). Install the matching torch and torchvision wheels before installing `.[dev]`.

## Prepare inputs

Keep source images, feature caches, pretrained weights and outputs in authorized storage outside the checkout. The example uses Bash paths. Substitute local paths consistently.

1. Match the slide identities in the [inventory](../../metadata/dataset_inventory.csv). If starting from raw slides, follow the [full dataset workflow](full-dataset.md) to create `/data/patches/slides/<slide_id>/augmentation/patch_views.h5`.
2. Obtain [official KimiaNet weights](amil-validation.md#genuine-kimianet-weights). Use an existing verified HDF5 or run the extraction command below once. Omitting `--selection` requests the full inventory.
3. Validate the features and [patient partitions](../../splits/) against [the training configuration](../../configs/model-y.json).

```bash
lung-wsi-extract --patch-root /data/patches --inventory metadata/dataset_inventory.csv \
  --weights /data/weights/KimiaNetPyTorchWeights.pth --output /data/full-kimianet.h5 \
  --batch-size 8 --device cuda
lung-wsi-experiment validate --features /data/full-kimianet.h5 \
  --inventory metadata/dataset_inventory.csv --splits splits --config configs/model-y.json
```

## Train and test

Choose an unused output path. The command trains the dropout heads, freezes the calibration map and policies for each split, and evaluates Y. The published paired analysis uses the matching A observations separately.

```bash
lung-wsi-model-y --features /data/full-kimianet.h5 \
  --device cuda --output /runs/model-y
```

With a compatible sealed training directory from this checkout, supply `--training` in place of `--features` and omit `--device`. The stored training metadata fixes the device.

```bash
lung-wsi-model-y --training /runs/model-y-training --output /runs/scored-y
```

## Read the outputs

The sibling folder `model-y-training/` holds dropout training. Each `seed_*/` in the final output contains `validation.csv`, `policy.json`, `passes.npz`, `risk_y.json` and patch diagnostics. The run root contains `protocol.json`, `predictions.csv`, `metrics.csv` and `complete.json`. Column `y` is the calibrated tumor probability.

The [final report](../results/README.md) links the aggregate tables. For source-bound replay, use the [recorded execution](../research/protocol.md#recorded-execution) and matching environment. Reusing an incompatible training folder will fail the fingerprint checks.
