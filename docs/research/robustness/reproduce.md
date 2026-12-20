# Reproducing the robustness supplement

[Interpretation](README.md) · [Primary run](../../results/README.md) · [Primary verification](../../workflows/experiments.md)

## Public checks

From the Model X checkout with the [development dependencies](../../../README.md#setup--usage) installed, run the following commands.

```bash
python -m pytest -q tests/test_robustness_supplement.py
python scripts/plot_robustness.py
```

These checks cover the table identities, paired counts, the weighted AUROC implementation, transformation behavior, selected epochs, the figure and public file hashes. Recomputing bootstrap intervals requires private slide-level scores. Aggregate tables cannot recover within-patient dependence.

| File | Unit and interpretation |
| --- | --- |
| [splits.csv](splits.csv) | One row per split, input condition and training or inference control. Threshold 0.5. Brier is mean squared probability error. |
| [means.csv](means.csv) | Equal means over the conditions in a scope and five splits. `loss` is clean minus stressed AUROC. |
| [contrasts.csv](contrasts.csv) | Left minus right AUROC on clean or stressed inputs. `drop_reduction` is the stressed gap minus the clean gap. Endpoints are paired patient bootstrap percentiles. |
| [errors.csv](errors.csv) | Counts by seed, condition and class. `n` includes the full class. The four outcome columns partition `clean_both_correct`. |
| [fits.csv](fits.csv) · [epochs.csv](epochs.csv) | 75 retrained fold heads, checkpoint and original history hashes, plus 1,807 epochs of training and validation measurements. |
| [provenance.json](provenance.json) | Executed source hashes, input references, run seals, environment and public artifact digests. |

The codes `a` and `x` denote the original methods. `fold_mean` averages all five A folds. `optimizer` uses clean inputs with the X training settings. `multiview` adds the three perturbed views with no consistency penalty. The prefix `single_` selects one fold by highest validation AUROC, then lowest validation loss and fold index. The prefix `omit_` names a family excluded during retraining. These controls are part of the analysis and do not replace the primary methods.

## Required local artifacts

The scripts expect the sealed A training and test directories, the full X evaluation directory including controls and fold checkpoints, the original 12 feature sidecars, clean KimiaNet features, the original RGB patch store and the verified encoder weights. See the [primary provenance](../../results/provenance.json). An export containing only the public A and X results lacks the control scores. The original implementation for the controlled run is in commit `44c30119437bfffd7d6f1e18a5a54cc23c2a1f42`.

The following Bash example describes the file layout. Run from this checkout. Set `DATA` to an absolute data root. The frozen A manifest must resolve to the original feature file. Strict replay of training requires the recorded Windows, CUDA, hardware and package environment. Use a shell that passes native paths to Python on that host. Output directories must be new.

```bash
set -eu
: "${DATA:?Set DATA to the original data root}"
RUNS="$DATA/experiments/lung-wsi-mil-research"
A="$RUNS/2026-12-13-axy/model-a"
X="$RUNS/2026-12-15-xy/model-x"
CACHE="$RUNS/2026-12-13-axy/model-x/corruption-cache"
WORK="$(mktemp -d)"
git archive be46fdb5cf955f8b5bad304cd66135a70fb02f81 src docs/results configs | tar -xf - -C "$WORK"
git archive 44c30119437bfffd7d6f1e18a5a54cc23c2a1f42 \
  src/lung_wsi_mil/robustness/analysis.py src/lung_wsi_mil/robustness/cases.py \
  src/lung_wsi_mil/robustness/pilot.py src/lung_wsi_mil/visualization/figures.py | tar -xf - -C "$WORK"
export PYTHONPATH="$WORK/src"
python scripts/family_holdout.py --baseline "$A" --cache "$CACHE" \
  --report "$WORK/docs/results" --output "$WORK/holdout"
python scripts/new_shifts.py --baseline "$A" --experiment "$X" \
  --report "$WORK/docs/results" --patches "$DATA/derived/patches" \
  --clean "$DATA/derived/features/kimianet.h5" \
  --weights "$DATA/models/pretrained/kimianet/KimiaNetPyTorchWeights.pth" \
  --output "$WORK/pixel-stress"
python scripts/audit_robustness.py --baseline "$A" --experiment "$X" \
  --report "$WORK/docs/results" --holdout "$WORK/holdout" \
  --shifts "$WORK/pixel-stress" --output "$WORK/tables"
```

The four restored modules match the source hashes required by the frozen A manifest. The training code remains the X implementation. The released training script has formatting and import cleanup. The released pixel script also resolves the checkpoint folder from the sealed arm specification. The executed hashes refer to the original scripts. New source fingerprints and serialized checkpoints can differ. The table analysis uses the published script and checks the original X–A estimates and confidence limits to absolute tolerance 10⁻⁸.

To repeat only the statistical analysis, use the existing sealed `holdout` and `pixel-stress` directories with a new output directory. With both optional arguments omitted, the analysis covers the original experiment and its matched controls only.
