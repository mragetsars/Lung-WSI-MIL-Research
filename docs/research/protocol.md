# Model A — Study protocol

[Overview](../../README.md) · [Run instructions](../workflows/pipeline.md) · [Final report](../results/README.md)

## Study population

The frozen [inventory](../../metadata/dataset_inventory.csv) identifies 694 TCGA-LUSC slides, 347 Tumor and 347 Normal, from 373 patients. Normal refers to solid tissue from the study cohort. Each slide contributes a bag of retained tissue patches. Frozen KimiaNet encodes each 512 × 512 patch at 5× into 1,024 features.

## Partitioning

The [patient partitions](../../splits/) use seeds 2, 3, 5, 7 and 11. Each seed reserves approximately one fifth of patients for testing. The development subset supplies five folds. A patient’s slides and all their patches remain in one partition for each fit. Patients may recur across outer test splits. See [split counts](../results/splits.csv) and [fold counts](../results/folds.csv).

## Model and optimization

A single attention head makes each test prediction. Training uses the original embeddings exclusively, even when the HDF5 file contains other views.

Adam optimizes binary cross-entropy on two slide bags per batch with learning rate 0.0001. A tolerance of 0.0001 governs patience resets. It does not alter checkpoint ranking. All 25 fits use a 128-unit attention layer, weight decay 0.00001, a 100-epoch cap and early stopping with patience 10.

## Validation and testing

Select the best epoch by decreasing validation AUROC and then increasing loss. Rank the five retained folds the same way, breaking an exact tie by fold order. Use the resulting head for every slide in the corresponding outer test set. The binary decision threshold is 0.5. Report split means with equal weight and sum confusion counts over the 699 test observations.

## Measurement details

The [selection table](../results/selection.csv) links the five selected folds and epochs to the corresponding test measurements. The model emits an attention weight for every retained patch. A heatmap requires source geometry and patch coordinates. It provides a way to inspect the model’s weighting of tissue.

## Recorded execution

The method uses the [original-view configuration](../../configs/amil-noaug.json) from [`02edc09`](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/02edc09d936dfc9e298bb1980ed7a07a2820c8ad). The paired training and test job ran on 13 December 2026 at [`8ace2d4`](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/8ace2d44b382734219f89e4c31479834d5667a67) with CUDA enabled.

The public tables use the final model names. The current [branch command](../../src/lung_wsi_mil/workflows/model_a.py) writes only the applicable prediction columns. Its source hash differs from the original job. The [manifest](../results/provenance.json) identifies the files that generated the published evidence. A new execution creates its own fingerprint.

For an exact source checkout, use the matching runtime, original external inputs and an empty destination. These commands require the indicated commits in the local repository. Keep the existing provenance checks enabled.

```bash
git worktree add --detach ../mil-a-replay 8ace2d44b382734219f89e4c31479834d5667a67
cd ../mil-a-replay
export PYTHONPATH=src
python -m lung_wsi_mil.experiments.cli train --features /data/full-kimianet.h5 \
  --inventory metadata/dataset_inventory.csv --splits splits \
  --config configs/amil-noaug.json --device cuda --output /runs/replay-a
python -m lung_wsi_mil.experiments.cli test --run-dir /runs/replay-a
```

See the [verification guide](../workflows/experiments.md) for the distinction between public aggregate checks and private artifact replay.
