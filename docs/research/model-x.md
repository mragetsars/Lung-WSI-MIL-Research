# Model X — Four-view robustness protocol

[Results, epoch histories and paired intervals](../results/2026-12-15/README.md) · [Earlier encoder pilot](../results/model-x-pilot.md)

The [ensemble workflow](../../src/lung_wsi_mil/workflows/robust_ensemble.py) defines Model X. For each training slide, four aligned bags share the same label and patch coordinates. Half the supervised weight goes to clean BCE and one sixth each to stain 2, defocus 1 and JPEG 2. Twice the Jensen–Shannon divergence of their Bernoulli predictions penalizes inconsistent scores. The training scheme draws on [AugMix](https://openreview.net/forum?id=S1gmrxHFvB). The views control removes this penalty. The clean control keeps the optimizer and uses only original bags.

The model averages five fold probabilities on a single input view at inference. The test loop repeats this operation on each input condition. The companion controls quantify what changes with the training views, consistency and fold averaging. A5 combines the five original-only checkpoints per split.

## Fixed perturbations

All effects operate on RGB after the existing tissue filter and before
ImageNet normalization and KimiaNet. Their seed is 81731. It sets
slide-level stain sign and focus location, and per-patch noise. Conditions
within each family share the same random draws across severities. Model
training and evaluation both use the same identity and order for retained
patches. The localized focus footprint derives from nearest patch centers to
a seeded patch anchor, independent of labels and attention.

| Family | Scope | Level 1 | Level 2 | Level 3 | Exposure during fitting |
|---|---|---:|---:|---:|---|
| H&E gain | Entire bag, opposing H/E gains and retained residual | ±12% | ±23% | ±34% | Level 2 |
| Local defocus | Nearest 35% of patches to an anchor, at least one patch | 0.8 px | 1.5 px | 2.5 px | Level 1 |
| JPEG | Entire bag, 4:2:0 JPEG re-encoding | 80 | 55 | 30 | Level 2 |
| Additive RGB noise | Entire bag, Gaussian noise in 8-bit intensity units | SD 2 | SD 5 | SD 9 | None |

The optical-density transform uses a fixed H&E-like basis with output clipped
to the RGB gamut. Defocus is Gaussian blur with a fixed affected fraction, with
edge handling at the tile boundary and no retile or tissue redetection. These
are simulations of image changes on an existing 5× grid. They are distinct from
scanner hardware shifts, tissue folds, physical tissue loss, pixel-level
acquisition pipelines or real site adaptation. A small or focal tumor can lie
inside the defocus region. Severity is deliberately retained in analyses and
cannot be treated as diagnostically equivalent without independent review.
Only one perturbation draw per family and slide is evaluated. Quantifying Monte
Carlo variability across draws and adding real rescan or external slides would
address different generalization claims.

## Prepare the cache

From the Model X checkout, use the Python 3.12 environment in the
[experiment guide](../workflows/experiments.md#inputs-and-preflight).
Point `PATCH_ROOT` at the directory containing
`slides/<slide_id>/augmentation/patch_views.h5`. Obtain the retained
35,366-patch full-cohort artifacts from the research server. The renderer
requires the exact RGB patch artifacts named by the clean cache. If artifacts
were regenerated, regenerate the clean cache from those same files. Inspect
the [raw WSI preparation workflow](../workflows/full-dataset.md) if neither
prepared input exists. Choose a fresh working directory.
This example assumes a Bash shell and CUDA. Use `DEVICE=cpu` for fallback.

```bash
set -euo pipefail
INVENTORY=metadata/dataset_inventory.csv
PATCH_ROOT=/external/TCGA_LUSC_HDF
FEATURES=/external/features/full694-kimianet.h5
WEIGHTS=/external/weights/KimiaNetPyTorchWeights.pth
OUT=/external/outputs/prepared
CACHE="$OUT/conditions"
DEVICE=cuda
mkdir -p "$OUT"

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

## Train and evaluate

```bash
lung-wsi-model-x --features "$FEATURES" --cache "$CACHE" \
  --device "$DEVICE" --output "$OUT/model-x"
```

The command trains the original-only reference under this checkout in `$OUT/model-x-training`. It validates the 12 sidecars and fits 25 X heads and 50 matched control heads under `$OUT/model-x`. The output directory must be new.

To reuse the study's original-only training directory, use the following command with paths to the compatible inputs. The published baseline was executed under `8ace2d4`. Its recorded experiment modules match this branch. A fresh standalone A checkout has a different code fingerprint. Keep the existing provenance checks enabled.

```bash
lung-wsi-model-x --training /runs/paired-baseline \
  --cache /data/conditions --output /runs/model-x
```

## Outputs

- `protocol.json` binds source, baseline fingerprint, all condition hashes and settings. `complete.json` verifies the sealed files.
- Each arm stores `history.csv` and `best.pt` per seed and fold. `checkpoints.csv` records selected epochs and validation metrics.
- `predictions.csv` and `metrics.csv` retain the original output keys mapped in [provenance](../results/2026-12-15/provenance.json). Read the current model column using `runs.X.recorded_output_key`.
- Compressed attention archives concatenate patch vectors in slide order, with boundaries from `lengths`. Overlap uses the ten largest attention weights or all patches on shorter slides. Attention can redistribute under degradation and has no lesion-level reference here.

The analysis is conditional on the fixed grid and one perturbation draw. Scanner changes, tissue loss, real rescans and independent acquisition sites were outside the experiment. See [KimiaNet pretraining](https://doi.org/10.1016/j.media.2021.102032) for encoder provenance.
