# Model Y — Architecture

## Input contract

The [inventory](../metadata/dataset_inventory.csv) binds each slide to a patient and a binary label. [Preprocessing](workflows/preprocessing.md) produces level-0 coordinates. [Patch storage](data/augmentation.md) preserves the order of retained patches. Frozen [feature extraction](../src/lung_wsi_mil/features/) keeps embeddings and coordinates aligned.

## Slide classifier

The [AMIL head](../src/lung_wsi_mil/mil/amil.py) maps each 1,024-component embedding to a scalar attention score through a 128-unit tanh layer. Softmax over valid patches produces weights that sum to one per slide. A weighted sum yields a slide vector for the binary classifier. The model returns probability, class and attention.

## Workflow

The [entry point](../src/lung_wsi_mil/workflows/model_y.py) loads [the training configuration](../configs/model-y.json) and the [patient partitions](../splits/). The [calibration workflow](../src/lung_wsi_mil/workflows/calibrated_ensemble.py) fits the out-of-fold calibrators and entropy cutoffs. It dispatches test inference and stores individual draws outside the repository.

## Artifact boundaries

The sibling folder `model-y-training/` holds dropout training. Each `seed_*/` in the final output contains `validation.csv`, `policy.json`, `passes.npz`, `risk_y.json` and patch diagnostics. The run root contains `protocol.json`, `predictions.csv`, `metrics.csv` and `complete.json`. Column `y` is the calibrated tumor probability.

The [protocol](research/protocol.md) specifies how validation determines the test procedure. The [results](results/README.md) summarize the full evaluation. [Two open-access examples](examples/README.md) illustrate slide-level decisions and attention. Source, data, configuration and runtime fingerprints protect training reuse. The [workspace guide](development/workspace.md) describes the storage layout.
