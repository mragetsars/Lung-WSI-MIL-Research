# Model X · Robustness-Enhanced AMIL

Model X tests whether paired training on deliberately degraded views can reduce
the sensitivity of a frozen-encoder AMIL system to tissue image degradation while
preserving clean slide discrimination. It uses the same AMIL inference model,
KimiaNet checkpoint, 1,024-feature patch vectors, patient groups and five
outer splits with five inner folds as Model A. The 694-slide matched A/X
comparison uses the original held-out splits. The
[development pilot](../results/model-x-pilot.md) measures real encoder sensitivity
on four TCGA-LUSC slides.

## Four-view robustness study

The original three-view study below remains reproducible. The follow-up uses the
same patient partitions, frozen KimiaNet features and 12 aligned RGB corruption
caches. It was designed after observing JPEG sensitivity on those test splits.
Treat estimates as exploratory internal comparisons. Only noise is an entirely
untrained corruption family in the follow-up.

Use a completed original-only A run made with the training code at `8ace2d4`
and the cache from the commands below. The parent run, feature provenance,
patient splits, checkpoints and all sidecars are verified before fitting.
Choose a fresh output directory outside this checkout.

```bash
python -m lung_wsi_mil.workflows.robust_ensemble \
  --baseline /runs/model-a --cache /runs/model-x/corruption-cache \
  --output /runs/four-view
```

Per split, each of five folds trains three AMIL heads from matched initializations
and slide orders. A masked batch contains 16 variable-length slides. AdamW uses
a learning rate of 0.0006 and the parent weight decay. Selection maximizes clean
validation AUROC, breaking ties by BCE, with a 100-epoch cap and patience of 10
in the reference run. No encoder updates or test-time fitting occur.

- **Clean control** uses only original bags.
- **Views control** assigns half the BCE weight to the original and the rest
  equally to stain 2, local defocus 1 and JPEG 2.
- **X2** adds twice the Jensen-Shannon divergence of the four Bernoulli predictions.
  The consistency objective draws on [AugMix](https://openreview.net/forum?id=S1gmrxHFvB).
  Patch attention may move when tissue becomes obscured.
- **A5** averages probabilities from the five original A checkpoints in the
  same split. All primary ensemble results average probabilities within a split.
  The single-fold columns use only validation selection.

Across five splits, the mean AUROCs on clean slides and across all 12 conditions
were 0.9783 / 0.9492 for the original A, 0.9876 / 0.9634 for A5,
0.9888 / 0.9636 for the clean control, 0.9886 / 0.9815 for the views control
and 0.9911 / 0.9864 for X2. At JPEG quality 30, specificity at 0.5 increased
from 0.0980 for A to 0.8511 for X2. The independent effect of consistency on
clean AUROC remains uncertain. External acquisition sites were not evaluated.

The output includes `protocol.json`, epoch histories, validation-selected
`best.pt` state dictionaries, `checkpoints.csv`, per-condition predictions
and metrics, and patch-aligned attention archives. Load each trusted checkpoint
using `torch.load(path, weights_only=True, map_location="cpu")["model_state"]`
with the parent AMIL dimensions. Each attention archive concatenates patch
vectors in stored slide order, with boundaries given by `lengths`. The top-10
overlap uses all available patches on shorter slides. No patient-level artifacts
are distributed in this repository.

## Original three-view protocol

## Research basis

- Ilse et al. introduced trainable attention pooling for weakly supervised bag
  classification. Afonso et al. compared attention-based designs using a balanced
  694-slide TCGA-LUSC sample and reported AMIL AUROC of 0.971 ± 0.015 for
  tumor detection. They discuss limitations of using attention weights to localize
  tissue findings. Model A is the repository's original-only control at
  `02edc09`. The repository's historical 0.9740 held-out mean comes from the
  earlier **augmented** three-view experiment. The historical transformations jointly applied H/E
  perturbation, blur and geometric changes independently per patch. They leave the
  effect of individual corruption classes and slide-level coupling unresolved.
  [Ilse et al., ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html) ·
  [Afonso et al., JPI 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11665302/) ·
  [Earlier augmentation](../data/augmentation.md) ·
  [Historical full run](../results/full-cohort-run-2026-11-03.md)
- HistoQC documented sources of technical variation in TCGA slides. Howard et al.
  showed site signatures can persist after stain augmentation and normalization
  and can bias internal validation. Kömen et al.'s PathoROB uses genuinely
  heterogeneous imaging settings and finds that pathology encoders preserve
  technical signals. These findings motivate controlled perturbations to
  diagnose sensitivity and an eventual external-site study. TCGA patient
  grouping addresses patient leakage while leaving acquisition-site
  confounding possible. [Janowczyk et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6552675/) ·
  [Howard et al., 2021](https://www.nature.com/articles/s41467-021-24698-1) ·
  [Kömen et al., 2026](https://www.nature.com/articles/s41467-026-73923-2)
- Tellez et al. compared augmentation and normalization on multicenter
  patch tasks. Shen et al. proposed sampling plausible stain styles when
  training encoders. H&E separation motivates a bounded optical-density
  transform, while the WSI acquisition process motivates sharing its parameters
  across a bag. Fitting a stain-style distribution or updating an encoder would
  change the question and computational budget. The fixed transform can be
  audited at a patch level before fitting the downstream model.
  [Tellez et al., 2019](https://arxiv.org/abs/1902.06543) ·
  [Shen et al., MICCAI 2022](https://arxiv.org/abs/2206.12694) ·
  [Macenko et al., ISBI 2009](https://www.cs.unc.edu/~mn/sites/default/files/macenko2009.pdf)
- Controlled severity ladders and held-out corruption families follow common
  corruption benchmarks. Histopathology benchmarks have included stain,
  noise, focus and digital corruption at the patch level. MIL requires a
  separate choice about the correlation and spatial extent of damage across
  instances. Imaging proxies also preserve access to matched clean observations.
  [Hendrycks and Dietterich, ICLR 2019](https://arxiv.org/abs/1903.12261) ·
  [Digital pathology corruption benchmark, 2022 preprint](https://arxiv.org/abs/2206.14973) ·
  [PathCLIP benchmark](https://pmc.ncbi.nlm.nih.gov/articles/PMC11811322/)
- AugMix established a precedent for probability consistency in natural images.
  MHIM-MIL used a teacher and consistency with salient-instance masking. Here the
  clean prediction serves as a per-step target for physically perturbed,
  coordinate-matched bags. The contribution to test is the paired WSI study
  design, a low-cost adaptation of consistency, and attribution of changes in
  the slide score to feature displacement and attention redistribution.
  [Hendrycks et al., ICLR 2020](https://arxiv.org/abs/1912.02781) ·
  [Tang et al., ICCV 2023](https://arxiv.org/abs/2307.15254)

## Model and controls

For each slide the training loader returns the clean bag, stain level 1 and
defocus level 1. All three use the same patch coordinates, order and slide label.
Each slide batch takes one Adam step. Model X minimizes mean binary
cross-entropy over the three views plus the mean over the two shifted views of
`(p_shifted - stop_gradient(p_clean))²`, with coefficient 1.0. The clean view
still receives its supervised gradient. The asymmetric penalty asks the shifted
branch to preserve clean evidence and avoids fitting clean predictions directly
to uncertain degraded predictions. Probability matching is bounded and adds
minimal compute. Saturated scores can reduce its gradient. Clean mistakes can
also be propagated, which is why the shifted supervised loss remains present.
We do not force attention alignment because localized damage can warrant
redirecting attention to other tissue.

| Arm | Views per slide | Consistency weight | Role |
|---|---|---:|---|
| A | Clean | — | Immutable experimental reference |
| X augmentation only | Clean, stain 1, defocus 1 | 0 | Controls for the extra views and bag forwards |
| X | Clean, stain 1, defocus 1 | 1 | Proposed Model X |

The frozen config inherits the original optimizer, equal slide-batch ordering,
initialization by seed and fold, maximum 100 epochs and clean-validation early
stopping. Checkpoints and the primary fold are selected by clean AUROC, then
clean loss, then the earliest tied fold index. End-to-end costs differ because
X evaluates three training view-bags per slide and stopping can change the total
number of epochs. The existing normalized RGB pipeline and official KimiaNet
weights are shared. Deployment requires one AMIL forward per bag, with the
same trainable parameter count and no extra feature pass. Model Z can reuse the
robustness dataset/penalty alongside Model Y's inference machinery. A combined
run will need its own interaction study and calibration.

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
| H&E gain | Entire bag, opposing H/E gains and retained residual | ±12% | ±23% | ±34% | Level 1 |
| Local defocus | Nearest 35% of patches to an anchor, at least one patch | 0.8 px | 1.5 px | 2.5 px | Level 1 |
| JPEG | Entire bag, 4:2:0 JPEG re-encoding | 80 | 55 | 30 | None |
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

## Prespecified evaluation

1. Use the existing frozen inventory and patient partitions. Run all 25 fits
   per arm. Develop with clean validation and, if needed, matching
   out-of-fold degraded validation. OOF plots summarize development and use
   inner selected epochs. Record all revisions before any outer test inference.
2. On held-out test patients, score the selected model for each seed against
   the same 13 aligned bags per slide (clean and four families × three levels).
   Unseen JPEG/noise mean AUROC is the primary robustness outcome. Compute
   the A/X AUROC difference within each condition and seed, average the three
   severities per family and give both families and all five seeds equal weights.
   Report the clean AUROC difference as the co-primary performance check.
   The research target requires the unseen-family 95% lower bound to exceed
   zero and the clean 95% lower bound to exceed −0.02 absolute AUROC. The
   0.02 tolerance is a project design choice. It has no clinical calibration.
3. Report all-family and per-condition differences, plus the *reduction in
   clean-to-corrupted AUROC drop* (corrupted difference minus clean difference).
   Compare the augmentation-only control against A and X against the control.
   Interpret per-condition intervals as exploratory. Report AP, sensitivity,
   specificity and balanced accuracy with the frozen threshold 0.5.
4. Resample unique test patients jointly with replacement. A patient carries
   the same multiplicity across seeds, arms, conditions and all their slides.
   Recompute AUROC within seed then average the contrasts. Discard a draw
   jointly if any seed lacks either class. These percentile intervals describe
   slide discrimination across the observed patients with these fitted models
   and corruption draws. They omit population, retraining and cross-site
   uncertainty. No patient-level pooled classifier or independent-seed test is
   implied. Clean development intervals are descriptive.
5. For each model record probability change, threshold flips, clean-correct
   to corrupted-wrong transitions and affected attention mass. Export all
   degradation errors. Use the largest absolute probability change within
   each of A-only, X-only and shared degradation errors for illustrative
   attention maps, with stable condition/seed/slide tie-breaks. The maps are
   illustrative failures selected after scoring and should be interpreted with
   independent tissue review.

### What can cause AMIL sensitivity?

Let `x_i` be the original embedding, `x'_i` its degraded counterpart and
`a_i, a'_i` the two attention vectors. With the shared linear slide-logit
head of weights `w`, the total change is exactly the sum of

- **Feature displacement with attention held fixed**:
  `wᵀ Σ_i a_i (x'_i - x_i)`
- **Attention redistribution on the changed features**:
  `wᵀ Σ_i (a'_i - a_i) x'_i`

The counterfactual is order-dependent and model-specific. It gives a
mechanistic description of the forward pass. Report signed shifts per slide
and mean absolute shifts by condition. Also report attention total variation
`0.5 Σ_i |a'_i − a_i|`. Small aggregate output drift can coexist with large
cancelling terms or attention changes. Conversely, large patch embedding
displacement can be orthogonal to the classifier direction. The real pilot
measures representation movement and currently provides no estimates of
Model A classification sensitivity.

## Reproduce the complete comparison

From the Model X checkout, use the Python 3.12 environment in the
[experiment guide](../workflows/experiments.md#inputs-and-preflight).
Point `PATCH_ROOT` at the directory containing
`slides/<slide_id>/augmentation/patch_views.h5`. Obtain the retained
35,366-patch full-cohort artifacts from the research server. The renderer
requires the exact RGB patch artifacts named by the clean cache. If artifacts
were regenerated, regenerate the clean cache from those same files. Inspect
the [raw WSI preparation workflow](../workflows/full-dataset.md) if neither
prepared input exists. Set all paths before running on the authorized host.
This example assumes a Bash shell and CUDA. Use `DEVICE=cpu` for fallback.

```bash
set -euo pipefail
INVENTORY=metadata/dataset_inventory.csv
PATCH_ROOT=/external/TCGA_LUSC_HDF
FEATURES=/external/features/full694-kimianet.h5
WEIGHTS=/external/weights/KimiaNetPyTorchWeights.pth
OUT=/external/outputs/model-x-v1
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

args=(--features "$FEATURES" --inventory "$INVENTORY" --splits splits --device "$DEVICE")
time lung-wsi-experiment train "${args[@]}" \
  --config configs/amil-noaug.json --output "$OUT/a"
time lung-wsi-experiment train "${args[@]}" --robustness-cache "$CACHE" \
  --config configs/model-x.json --output "$OUT/x"
time lung-wsi-experiment train "${args[@]}" --robustness-cache "$CACHE" \
  --config configs/model-x-aug-only.json --output "$OUT/aug-only"

# Development analysis uses the same inner validation folds in both arms.
lung-wsi-robustness compare --baseline "$OUT/a" --candidate "$OUT/x" \
  --cache "$CACHE" --partition validation --output "$OUT/development-a-v-x"

# After freezing the analysis, run the held-out comparison and the control.
lung-wsi-robustness compare --baseline "$OUT/a" --candidate "$OUT/x" \
  --cache "$CACHE" --resamples 10000 --output "$OUT/test-a-v-x"
lung-wsi-robustness compare --baseline "$OUT/a" --candidate "$OUT/aug-only" \
  --cache "$CACHE" --resamples 10000 --output "$OUT/test-a-v-aug"
lung-wsi-robustness compare --baseline "$OUT/aug-only" --candidate "$OUT/x" \
  --cache "$CACHE" --resamples 10000 --output "$OUT/test-aug-v-x"
```

- If training stops, add `--resume` to that training command. Each completed
  condition can be validated and reused. An interrupted condition is rebuilt.
  Keep all runs on a stable checkout and use the same runtime for train and
  compare. Both arms can also use the existing clean `lung-wsi-experiment test`
  command with the frozen run directory.
- `paired_slide_predictions.csv` includes fold/checkpoint IDs and paired
  outputs (`a` denotes the reference argument). `seed_metrics.csv`,
  `condition_means.csv`, `paired_auroc.csv` and `training_budget.csv` support
  publication tables. SVG/PNG severity curves and a forest plot accompany the
  tabular output. `degradation_errors.csv` and attention case panels support
  the qualitative review. Keep slide-level results outside Git.
- Each condition requires up to 35,366 additional encoder forwards at the patch
  level. Defocus computes only targeted patches. The 12 conditions use about
  1.62 GB of uncompressed embeddings before HDF5 overhead. The training views
  read about 290 MB of additional float32 values across the full cohort. RGB
  source verification reads and hashes roughly 60 GB per condition in the
  recorded preprocessing layout. For clean-input reproducibility, use the
  recorded encoder runtime where practical and report any numerical drift
  from re-embedding in a different runtime. Timings in the report are
  synchronized AMIL-only forward latencies. Measure extraction and training
  wall time and peak memory on the final host, with hardware and batch settings.
- KimiaNet pretraining used TCGA diagnostic slides. Patient-disjoint downstream
  splits do not certify encoder-level patient independence. Establish
  site-level and encoder-provenance guarantees separately for external claims.
  [Riasatian et al., 2021](https://doi.org/10.1016/j.media.2021.102032)
