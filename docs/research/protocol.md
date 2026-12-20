# Model X — Study protocol

[Overview](../../README.md) · [Run instructions](../workflows/pipeline.md) · [Final report](../results/README.md)

## Study population

The frozen [inventory](../../metadata/dataset_inventory.csv) identifies 694 TCGA-LUSC slides, 347 Tumor and 347 Normal, from 373 patients. Normal refers to solid tissue from the study cohort. Each slide contributes a bag of retained tissue patches. Frozen KimiaNet encodes each 512 × 512 patch at 5× into 1,024 features.

## Partitioning

The [patient partitions](../../splits/) use seeds 2, 3, 5, 7 and 11. Each seed reserves approximately one fifth of patients for testing. The development subset supplies five folds. A patient’s slides and all their patches remain in one partition for each fit. Patients may recur across outer test splits. See [split counts](../results/splits.csv) and [fold counts](../results/folds.csv).

## Model and optimization

The [robust ensemble](../../src/lung_wsi_mil/workflows/robust_ensemble.py) fits four aligned bags for the same slide. They share patch identities, coordinates and one slide label. Model A uses its selected original-view checkpoint for the same test patients.

AdamW uses learning rate 0.0006 and batches of 16 slides. The original bag receives half the binary cross-entropy weight. Stain level 2, defocus level 1 and JPEG level 2 each receive one sixth. The loss adds twice the Jensen–Shannon divergence between the four Bernoulli predictions to encourage consistent scores. All 25 fits use a 128-unit attention layer, weight decay 0.00001, a 100-epoch cap and early stopping with patience 10.

## Validation and testing

Rank epochs by clean validation AUROC, breaking ties by lower binary cross-entropy. Retain all five best fold checkpoints in each split. For each test condition, run the five heads on that one view and average the five probabilities. The reference uses the fold chosen by A on its validation split. The binary decision threshold is 0.5. Report split means with equal weight and sum confusion counts over the 699 test observations.

## Measurement details

The renderer transforms retained RGB patches before normalization and frozen KimiaNet extraction. Seed 81731 controls stain direction, the local focus anchor and noise. Within a family, severity levels share random draws. No slide label or attention map guides the perturbations.

| Family | Scope | Level 1 | Level 2 | Level 3 | Exposure during fitting |
|---|---|---:|---:|---:|---|
| H&E gain | Entire bag, opposing H/E gains and retained residual | ±12% | ±23% | ±34% | Level 2 |
| Local defocus | Nearest 35% of patches to an anchor, at least one patch | 0.8 px | 1.5 px | 2.5 px | Level 1 |
| JPEG | Entire bag, 4:2:0 JPEG re-encoding | 80 | 55 | 30 | Level 2 |
| Additive RGB noise | Entire bag, Gaussian noise in 8-bit intensity units | SD 2 | SD 5 | SD 9 | None |

Averages give equal weight to all 12 perturbations. For each paired bootstrap draw, subtract the clean AUROC gain from the perturbed gain to estimate the reduction in performance loss. The [condition table](../results/stress.csv) also records probability movement, class flips and new errors. These image manipulations simulate specified changes on a fixed patch grid. They do not capture all variation across scanners, specimens or sites.

## Prepare the cache

Point `PATCH_ROOT` at the directory containing
`slides/<slide_id>/augmentation/patch_views.h5`. Obtain the retained
35,366-patch full-cohort artifacts from authorized storage. The renderer
requires the exact RGB patch artifacts named by the clean cache. If artifacts
were regenerated, regenerate the clean cache from those same files. Inspect
the [raw WSI preparation workflow](../workflows/full-dataset.md) if neither
prepared input exists. Choose a fresh working directory.
This example assumes a Bash shell and CUDA. Use `DEVICE=cpu` for fallback.

```bash
set -euo pipefail
INVENTORY=metadata/dataset_inventory.csv
PATCH_ROOT=/data/patches
FEATURES=/data/full-kimianet.h5
WEIGHTS=/data/weights/KimiaNetPyTorchWeights.pth
CACHE=/data/conditions
DEVICE=cuda
mkdir -p "$CACHE"

# Generate only if the matching verified cache is absent.
if [ ! -f "$FEATURES" ]; then
  lung-wsi-extract --patch-root "$PATCH_ROOT" --inventory "$INVENTORY" \
    --weights "$WEIGHTS" --output "$FEATURES" --batch-size 8 --device "$DEVICE"
fi

for family in stain defocus jpeg noise; do
  for severity in 1 2 3; do
    lung-wsi-robustness extract --features "$FEATURES" --inventory "$INVENTORY" \
      --patch-root "$PATCH_ROOT" --weights "$WEIGHTS" --output "$CACHE" \
      --condition "$family-$severity" --batch-size 8 --device "$DEVICE" --reuse
  done
done
```

## Recorded execution

The 15 December 2026 [evaluation source](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/44c30119437bfffd7d6f1e18a5a54cc23c2a1f42) binds the baseline trained at [`8ace2d4`](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/8ace2d44b382734219f89e4c31479834d5667a67) to the 12 sidecar hashes. The reference probability for each perturbed slide comes from its selected A fold. The clean A scores use the primary A test export. Their maximum absolute difference from the batched clean reference probabilities is below 0.000001.

The public tables use the final model names. The current [branch command](../../src/lung_wsi_mil/workflows/model_x.py) writes only the applicable prediction columns. Its source hash differs from the original job. The [manifest](../results/provenance.json) identifies the files that generated the published evidence. A new execution creates its own fingerprint.

For an exact source checkout, use the matching runtime, original external inputs and an empty destination. These commands require the indicated commits in the local repository. Keep the existing provenance checks enabled.

```bash
git worktree add --detach ../mil-x-replay 44c30119437bfffd7d6f1e18a5a54cc23c2a1f42
cd ../mil-x-replay
PYTHONPATH=src python -m lung_wsi_mil.workflows.robust_ensemble \
  --baseline /runs/archived-baseline --cache /data/conditions --output /runs/replay-x
```

See the [verification guide](../workflows/experiments.md) for the distinction between public aggregate checks and private artifact replay.

## Supplementary experiments

The [supplement](robustness/README.md) evaluates the contributions of model averaging, the training recipe and consistency. It also distinguishes removing a family from the evaluation average from excluding it during training. All additional analyses are exploratory. They leave the original 12-condition benchmark and selected checkpoints unchanged.
