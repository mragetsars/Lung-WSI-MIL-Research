# Model X — Architecture

## Input contract

The [inventory](../metadata/dataset_inventory.csv) binds each slide to a patient and a binary label. [Preprocessing](workflows/preprocessing.md) produces level-0 coordinates. [Patch storage](data/augmentation.md) preserves the order of retained patches. Frozen [feature extraction](../src/lung_wsi_mil/features/) keeps embeddings and coordinates aligned.

## Slide classifier

The [AMIL head](../src/lung_wsi_mil/mil/amil.py) maps each 1,024-component embedding to a scalar attention score through a 128-unit tanh layer. Softmax over valid patches produces weights that sum to one per slide. A weighted sum yields a slide vector for the binary classifier. The model returns probability, class and attention.

## Workflow

The [entry point](../src/lung_wsi_mil/workflows/model_x.py) loads [the training configuration](../configs/amil-noaug.json) and the [patient partitions](../splits/). The [robustness package](../src/lung_wsi_mil/robustness/) defines perturbations and validates the feature sidecars. The [ensemble workflow](../src/lung_wsi_mil/workflows/robust_ensemble.py) trains X, loads one selected A checkpoint per split and scores the two methods.

## Artifact boundaries

The sibling folder `model-x-training/` holds the paired reference training. The final output contains `x/seed_*/fold_*/best.pt` and `history.csv`, `checkpoints.csv`, per-condition attention, `protocol.json`, `predictions.csv`, `metrics.csv` and `complete.json`. The two score columns are `a` and `x`.

The [protocol](research/protocol.md) specifies how validation determines the test procedure. The [results](results/README.md) summarize the full evaluation. [Two open-access examples](examples/README.md) illustrate slide-level decisions and attention. Source, data, configuration and runtime fingerprints protect training reuse. The [workspace guide](development/workspace.md) describes the storage layout.
