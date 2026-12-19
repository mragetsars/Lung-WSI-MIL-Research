# Model Y — Calibrated MC Dropout protocol

[Results and referral analysis](../results/2026-12-15/README.md) · [Training settings](../../configs/model-y.json) · [Ensemble implementation](../../src/lung_wsi_mil/workflows/calibrated_ensemble.py)

This branch uses one calibrated five-fold AMIL ensemble for each outer split. The base trainer fits 25 heads on the Original view with dropout 0.25. It selects a checkpoint for each fold using validation AUROC and loss. A forward pass with dropout disabled supplies a matched control.

## Train and evaluate

Install the [project environment](../../README.md#setup--usage) and choose a new external output path. Use the same frozen inventory, splits and 1,024-dimensional feature cache as the paired baseline.

```bash
lung-wsi-model-y --features /data/full-kimianet.h5 \
  --device cuda --output /runs/model-y
```

The command writes the training stage to `/runs/model-y-training` and the final ensemble to `/runs/model-y`. To score an existing training directory produced by this checkout, supply its path directly and choose a new destination.

```bash
lung-wsi-model-y --training /runs/model-y-training --output /runs/recalibrated
```

## Archived weights

The archived December 13 training directory binds the exact module hashes in `567a5d0`. The December 15 ensemble workflow at `390edd0` shares those modules. Subsequent formatting changed their byte hashes. To repeat the archived scoring run, use this isolated checkout with the matching study runtime and authorized inputs. Leave the existing run directories intact.

```bash
git worktree add --detach ../mil-y-replay 390edd094a30e0e0ad0fef799ebd569ff3a897fa
cd ../mil-y-replay
PYTHONPATH=src python -m lung_wsi_mil.workflows.calibrated_ensemble \
  --run-dir /runs/archived-training --output /runs/new-evaluation
```

## Freeze before test

1. Generate 30 dropout draws per validation slide from its held-out fold. Verify that every development slide appears once and that test patients are absent.
2. Fit a positive-slope sigmoid on clipped log odds of MC means. Penalize the squared distance to unit slope and zero bias with coefficient 0.0025.
3. Fit entropy cutoffs separately for deterministic, uncalibrated MC and calibrated probabilities, targeting 70%, 80% and 90% coverage. Accept ties at the cutoff. Freeze all splits before scoring the test sets.
4. Average 150 stochastic probabilities per test observation. Apply the corresponding calibration map, classify at 0.5 and apply the frozen entropy thresholds. Report observed coverage with risk.

## Outputs

- `protocol.json` binds source, parent training fingerprint and settings. `complete.json` seals the results.
- Each seed includes `policy.json`, `validation.csv`, `passes.npz`, risk curves and patch diagnostics. Raw variances use the probability scale before calibration.
- `predictions.csv` and `metrics.csv` retain the original output keys mapped in [provenance](../results/2026-12-15/provenance.json). Read the current model column using `runs.Y.recorded_output_key`.
- The head-level test command is a separate diagnostic. Use the branch command for the calibrated results. Attention and probability maps describe model behavior without lesion-level reference labels.

The design draws on [MC Dropout](https://proceedings.mlr.press/v48/gal16.html), [deep ensembles](https://papers.nips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html), [probability calibration](https://proceedings.mlr.press/v70/guo17a.html) and [referral in digital pathology](https://pmc.ncbi.nlm.nih.gov/articles/PMC9630455/). Training patients overlap between fold members. Prior test results informed this analysis, and independent calibration remains a priority.
