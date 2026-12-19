# Model Y — Study protocol

[Overview](../../README.md) · [Run instructions](../workflows/pipeline.md) · [Final report](../results/README.md)

## Study population

The frozen [inventory](../../metadata/dataset_inventory.csv) identifies 694 TCGA-LUSC slides, 347 Tumor and 347 Normal, from 373 patients. Normal refers to solid tissue from the study cohort. Each slide contributes a bag of retained tissue patches. Frozen KimiaNet encodes each 512 × 512 patch at 5× into 1,024 features.

## Partitioning

The [patient partitions](../../splits/) use seeds 2, 3, 5, 7 and 11. Each seed reserves approximately one fifth of patients for testing. The development subset supplies five folds. A patient’s slides and all their patches remain in one partition for each fit. Patients may recur across outer test splits. See [split counts](../results/splits.csv) and [fold counts](../results/folds.csv).

## Model and optimization

The [calibrated ensemble](../../src/lung_wsi_mil/workflows/calibrated_ensemble.py) uses original bags and dropout in the attention and classification paths. It separates the estimated probability of Tumor from the decision to request review.

Adam optimizes binary cross-entropy with learning rate 0.0001, batches of two slides and dropout probability 0.25. Patience resets use a tolerance of 0.0001. Each fold contributes the epoch with highest validation AUROC, breaking ties by lower loss. All 25 fits use a 128-unit attention layer, weight decay 0.00001, a 100-epoch cap and early stopping with patience 10.

## Validation and testing

For every development slide, collect 30 stochastic predictions from the one fold that excluded it. Check that the out-of-fold predictions cover the development set exactly once and exclude test patients. Fit the calibrator and three entropy thresholds before scoring any test split. On test slides average 150 draws (30 per fold), then calibrate that single mean. The binary decision threshold is 0.5. Report split means with equal weight and sum confusion counts over the 699 test observations.

## Measurement details

Within each split, clip the out-of-fold probability to [10⁻⁶, 1 − 10⁻⁶]. Fit a sigmoid on its log odds with positive slope and an intercept. Minimize mean negative log-likelihood plus 0.0025 times the squared distance from unit slope and zero intercept.

Use the entropy of the calibrated probability to rank uncertainty. Accept observations with entropy at or below the fitted cutoff. The validation targets are 70%, 80% and 90%. Keep ties at the cutoff and report the observed test coverage alongside the error fraction among accepted predictions.

The [policy table](../results/policies.csv) uses the frozen cutoffs. The [risk–coverage curve](../results/risk-coverage.csv) answers a separate descriptive question by ranking test observations. The paired A analysis derives entropy cutoffs from its selected validation scores. Use the [Model A export](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline/docs/results) for clean reference scores.

## Recorded execution

Training ran at [`567a5d0`](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/567a5d09d4ee635dfdeb55914c424a1bcae37654) on 13 December 2026. Evaluation at [`390edd0`](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/390edd094a30e0e0ad0fef799ebd569ff3a897fa) on 15 December reused those exact weights. The evaluation parent and training fingerprint are equal. Both stages form a single experiment.

The public tables use the final model names. The current [branch command](../../src/lung_wsi_mil/workflows/model_y.py) writes only the applicable prediction columns. Its source hash differs from the original job. The [manifest](../results/provenance.json) identifies the files that generated the published evidence. A new execution creates its own fingerprint.

For an exact source checkout, use the matching runtime, original external inputs and an empty destination. These commands require the indicated commits in the local repository. Keep the existing provenance checks enabled.

```bash
git worktree add --detach ../mil-y-replay 390edd094a30e0e0ad0fef799ebd569ff3a897fa
cd ../mil-y-replay
PYTHONPATH=src python -m lung_wsi_mil.workflows.calibrated_ensemble \
  --run-dir /runs/archived-training --output /runs/replay-y
```

See the [verification guide](../workflows/experiments.md) for the distinction between public aggregate checks and private artifact replay.
