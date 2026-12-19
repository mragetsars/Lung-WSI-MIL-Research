# Model A — Architecture

## Input contract

The [inventory](../metadata/dataset_inventory.csv) binds each slide to a patient and a binary label. [Preprocessing](workflows/preprocessing.md) produces level-0 coordinates. [Patch storage](data/augmentation.md) preserves the order of retained patches. Frozen [feature extraction](../src/lung_wsi_mil/features/) keeps embeddings and coordinates aligned.

## Slide classifier

The [AMIL head](../src/lung_wsi_mil/mil/amil.py) maps each 1,024-component embedding to a scalar attention score through a 128-unit tanh layer. Softmax over valid patches produces weights that sum to one per slide. A weighted sum yields a slide vector for the binary classifier. The model returns probability, class and attention.

## Workflow

The [entry point](../src/lung_wsi_mil/workflows/model_a.py) loads [the training configuration](../configs/amil-noaug.json) and the [patient partitions](../splits/). The [experiment pipeline](../src/lung_wsi_mil/experiments/pipeline.py) trains the folds and dispatches held-out evaluation. Its selection file connects training to testing.

## Artifact boundaries

The output contains `training/seed_*/fold_*/` with histories and checkpoints, `training/seed_*/selection.json` with the selected fold and `test/seed_*/` with predictions, metrics, patient bootstrap intervals, curves and attention. `test/summary.json` aggregates the five held-out splits.

The [protocol](research/protocol.md) specifies how validation determines the test procedure. The [results](results/README.md) summarize the full evaluation. [Two open-access examples](examples/README.md) illustrate slide-level decisions and attention. Source, data, configuration and runtime fingerprints protect training reuse. The [workspace guide](development/workspace.md) describes the storage layout.
