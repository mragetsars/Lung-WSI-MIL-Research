# Model A · AMIL-NoAug

AMIL-NoAug measures the effect of training augmentation in a paired
TCGA-LUSC experiment. Compare it with the augmented AMIL reference using
the same feature cache, cohort, split files, seeds, and runtime. The inherited pipeline comes from `eea648b2`. The [December comparison](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline/docs/results/2026-12-15) distinguishes the baseline reference (`02edc09`) from its paired execution (`8ace2d4`).

| Setting | AMIL-NoAug | Augmented AMIL reference |
| --- | --- | --- |
| Configuration | `configs/amil-noaug.json` | `configs/amil-reference.json` |
| `augmentation_enabled` | `false` | `true` by default |
| Training bags per slide per epoch | `Original` | `Original`, `Aug1`, `Aug2` |
| Validation and held-out test | One `Original` bag per slide | One `Original` bag per slide |
| Output directory in commands below | `amil-noaug` | `amil-reference` |

## Data and training protocol

Use the same provenance-verified full-cohort KimiaNet HDF5 as the reference
experiment. The frozen inventory covers 694 slides from 373 patients. Each
slide group stores float32 embeddings as `[3, N, 1024]` in `Original`, `Aug1`,
`Aug2` order, together with matching coordinates, label, and patient ID.
Preflight verifies the declared order and full cache checksums. The baseline
data loader reads only index `0` and leaves the cache intact. The cached
Original view uses the existing 512 × 512 patches at the reference 5× target
magnification, existing tissue filtering, deterministic RGB-to-tensor
conversion, and ImageNet mean/std normalization. Stain perturbation, Gaussian
blur, rotations, flips, and any other augmented view are absent from fitting.
KimiaNet is frozen and runs only during upstream feature extraction.

Both runs use 1,024-dimensional input, a 128-unit tanh attention network,
softmax attention, a sigmoid classifier, Xavier initialization, mean binary
cross-entropy, and Adam (`lr=0.0001`, weight decay `0.00001`, fixed learning
rate). The batch size is two slides. Each epoch uses the same shuffled
slide ordering and takes one optimizer step per slide batch regardless of
augmentation policy. Compared with the reference, AMIL-NoAug performs one
third as many bag forwards per completed training epoch. The mean loss is
computed over the bags actually in the batch. Early stopping may yield
different epoch counts and total optimizer updates across the two runs.

The five saved outer splits use seeds `2, 3, 5, 7, 11`, each with five
patient-disjoint inner folds. Preflight checks patient and slide separation,
label identity, and complete inner validation coverage. Each fit starts with
fresh seeded weights. It runs at most 100 epochs, with patience 10 and
`min_delta=0.0001`. Validation AUROC selects the epoch checkpoint, with
validation loss breaking ties. The primary test uses the validation-selected
fold for each seed. Its threshold is fixed at 0.5. The separate all-fold
delivery workflow can evaluate all 25 frozen checkpoints as supplementary
results. See the [reference protocol](../workflows/experiments.md).

## Run the experiment

From the repository root, install the project's dependencies in a Python 3.12
environment. Use the PyTorch 2.14.0 and torchvision 0.29.0 builds for the
target CPU or CUDA runtime.

```bash
python -m pip install -e '.[mil]'
```

Set `FEATURES` to the existing verified feature cache. If it is missing,
regenerate it from the saved patch artifacts and official KimiaNet weights
using the [feature extraction command](../workflows/experiments.md#inputs-and-preflight).
Use the raw WSIs if those patch artifacts also need to be recreated.
For both variants, use the same `DEVICE` and preserve the saved split files.

```bash
FEATURES=/external/features/full-kimianet.h5
RUN=../lung-wsi-mil-outputs/amil-noaug
DEVICE=cpu  # Use cuda in the same CUDA environment as the reference run.

lung-wsi-experiment validate --features "$FEATURES" \
  --inventory metadata/dataset_inventory.csv --splits splits \
  --config configs/amil-noaug.json

time lung-wsi-experiment train --features "$FEATURES" \
  --inventory metadata/dataset_inventory.csv --splits splits \
  --config configs/amil-noaug.json --device "$DEVICE" --output "$RUN"

time lung-wsi-experiment test --run-dir "$RUN"
```

Use `--resume` with the same training command to resume the same run. Each
epoch is checkpointed, and the run fingerprint binds configuration, source
code, environment, split files and feature HDF5. Output directories must be
new when starting an experiment. Test and resume also verify the run's
stored checksums. Evaluate older reference runs using their recorded commit
and environment because the artifact validator binds outputs to the original
executing code. The `time` commands above measure full-stage wall time,
including validation and I/O. Report them as end-to-end times.

The primary test writes per-seed metrics and attention CSVs. Add
`--patch-root /external/patches` to the initial test invocation if saved
geometry and thumbnails are available for spatial heatmaps. To reproduce
the optional 25-checkpoint held-out evaluation and complete heatmap set,
pass the same patch root to the existing delivery workflow.

```bash
lung-wsi-deliver-folds --run-dir "$RUN" --patch-root /external/patches \
  --output ../lung-wsi-mil-outputs/amil-noaug-all-folds
```

## Outputs

| Path under the primary run directory | Contents |
| --- | --- |
| `run.json`, `status.json`, `inputs/` | Frozen protocol, progress, input hashes and split snapshots |
| `training/seed_*/fold_*/` | Resumable optimizer state, best AMIL weights, train/validation history and validation predictions |
| `training/seed_*/selection.json` | Fold selected before held-out inference |
| `test/seed_*/predictions.csv` | Patient, slide, true label, probability, predicted class, model ID, seed, fold, patch count and checkpoint/input hashes |
| `test/seed_*/metrics.json`, `curves.json`, `patient_bootstrap.json` | AUROC, average precision, accuracy, balanced accuracy, precision, sensitivity (recall), specificity, F1, Brier score, log loss, confusion matrix, ROC/PR curves and patient-cluster 95% AUROC intervals |
| `test/predictions_all_seeds.csv`, `test/summary.json`, `test/report.md` | Combined predictions and per-seed and descriptive aggregate results, including mean and sample SD |

The repository reports non-interpolated average precision for the PR
summary. The intervals describe individual held-out seed results. Repeated
holdouts can share patients, so the cross-seed mean and SD are descriptive.

## Software verification

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
lung-wsi-experiment smoke --no-augmentation --epochs 1 \
  --output ../lung-wsi-mil-outputs/smoke-amil-noaug
```

The synthetic software smoke run exercises 25 fits and five primary held-out
evaluations. Its verified operations include one-view loading, optimization,
checkpointing and prediction export. These outputs verify the software.
The December comparison reports full-cohort results. Repeating training requires the external feature cache.
