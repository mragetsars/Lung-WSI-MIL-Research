# Lung WSI MIL Research

> Attention-based multiple instance learning for TCGA-LUSC whole-slide tumor classification.

![Python and PyTorch · Research in progress](assets/project-status.svg)

## Overview

This repository contains **Lung WSI MIL Research**, a research codebase for classifying TCGA-LUSC whole-slide images as Tumor or Normal and comparing training and evaluation variants under a common protocol.

The pipeline audits the cohort, extracts tissue patches, computes embeddings with **frozen KimiaNet**, and trains **attention-based multiple instance learning (AMIL)** on those embeddings. Patient-grouped splits keep all slides and derived views from each patient in one partition. The integrated branch starts from the original [Tumor-Detection](https://github.com/karmooPA/Tumor-Detection) implementation at `eea648b2bbf2a9cf5d1a270facd6f9db8252c0e9`.

## Project Objectives

| Model | Git branch | Current scope |
| --- | --- | --- |
| A · Baseline | `Model-A-Baseline` | AMIL trained with original-view embeddings only. See `docs/research/amil-noaug-baseline.md` on this branch. |
| X · Robustness-Enhanced | `Model-X-Robustness-Enhanced` | Paired corruption training and stress testing. |
| Y · Uncertainty-Aware | `Model-Y-Uncertainty-Aware` | MC Dropout, fold ensembles and validation-based referral. |
| Z · Integrated | `Model-Z-Integrated` | Default branch with the existing three-view AMIL implementation. Integration of X and Y is planned. |

## Methodology

| Item | Description |
|---|---|
| Dataset | TCGA-LUSC |
| Task | Binary slide-level Tumor / Normal classification |
| Frozen cohort | 694 slides: 347 per class |
| Patient count | 373 patients |
| Patch size | 512 × 512 pixels |
| Effective magnification | 5× |
| Tissue filtering | Retain patches with strictly more than 20% tissue |
| Feature extractor | Frozen KimiaNet |
| Feature dimension | 1,024 |
| MIL model | Attention-based Multiple Instance Learning (AMIL) |
| Evaluation design | 5 seeds × 5 folds = 25 model runs |

Some patients contribute both Normal and Tumor tissue. **All slides and all derived views from a patient are kept in the same data partition** to prevent patient-level leakage.

### End-to-end Pipeline

The figure below summarizes the implemented workflow, from cohort auditing through slide-level prediction and attention visualization.

![Whole-slide workflow from cohort preparation to held-out evaluation](assets/pipeline-overview.svg)

<details>
<summary>Read the 12 pipeline stages</summary>

1. **Dataset audit and patient-grouped splits** — audit the frozen GDC manifest, labels, patient identity, and available image evidence.
2. **WSI preprocessing** — read and standardize whole-slide images.
3. **Tissue detection** — identify tissue regions and generate binary tissue masks.
4. **Patch extraction** — extract 512 × 512 patches at effective 5× magnification.
5. **Patch quality control** — retain patches with strictly more than 20% tissue. No arbitrary slide-level patch-count cutoff is imposed.
6. **Multi-view augmentation** — create aligned Original, Aug1, and Aug2 views.
7. **HDF5 storage** — store aligned image views and metadata in lossless, chunked HDF5 files.
8. **Frozen feature extraction** — stream all three views through the genuine, frozen KimiaNet checkpoint to obtain 1,024-dimensional embeddings.
9. **AMIL training** — train attention-based MIL using view-bags, with padding removed during data loading.
10. **Validation-based model selection** — select checkpoints using validation data.
11. **Held-out evaluation** — run the five-fold × five-seed experiment.
12. **Outputs** — generate slide-level predictions, evaluation metrics, and attention visualizations.

</details>

## Repository Structure

```text
.
├── src/lung_wsi_mil/       # Installable audit, augmentation, data, features,
│                           # MIL, preprocessing, and workflow modules
├── scripts/                # Compatibility launchers and quality/acceptance tools
├── tests/                  # Portable tests and optional real-data/device checks
├── metadata/source/        # Byte-preserved frozen source documents
├── metadata/               # Cohort inventory and recorded evidence summaries
├── splits/                 # Frozen patient-aware reference partitions
├── configs/                # Explicit experiment defaults
├── requirements/           # Pinned dependency components
├── docs/                   # Architecture, workflows, results, and development notes
└── assets/                 # README figures and source notes
```

Additional project documentation:
- [Documentation index](docs/README.md)
- [AMIL validation guide](docs/workflows/amil-validation.md)
- [Experiment protocol](docs/workflows/experiments.md)
- [Roadmap implementation status](docs/development/roadmap-completion.md)
- [Ownership evidence](docs/development/ownership.md)
- [Pipeline history](docs/development/pipeline-history.md)
- [Contribution conventions](CONTRIBUTING.md)

## Setup & Usage

Use **Python 3.12** on 64-bit Linux/WSL or Windows.

### Create an environment

Linux / macOS / WSL:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.0 torchvision==0.29.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.0 torchvision==0.29.0 `
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

Install the selected `torch` / `torchvision` wheel pair before installing the project extra. For CUDA installation, use the commands in the [AMIL environment guide](docs/workflows/amil-validation.md).

### Optional install targets

| Command | Contents |
|---|---|
| `pip install -e .` | Preprocessing dependencies |
| `pip install -e ".[audit]"` | Frozen-source and local WSI audit support |
| `pip install -e ".[augmentation]"` | Three-view transforms and image HDF5 storage |
| `pip install -e ".[mil]"` | Augmentation, feature extraction, grouped splits, and MIL |
| `pip install -e ".[dev]"` | Complete runtime, pytest, Ruff, and packaging tools |

Dependency pins are defined in `requirements/` and consumed by `pyproject.toml`. The extras combine these components without duplicating pins. Offline audit functions use the Python standard library.

### Run the Pipeline

Prepare the external `Data/` directory and use a verified feature cache:

```powershell
lung-wsi-pipeline `
  --data-root 'D:\path\to\Data' `
  --run-name 'amil-reference-new' `
  --start-at features `
  --device cuda
```

Use:
- `--start-at raw` to begin from raw slides;
- `--start-at patches` to begin from preprocessed patch views; or
- `--start-at features` to begin from an existing verified feature cache.

The workflow uses the checked-in inventory, reference configuration, and patient splits. See the [pipeline workflow](docs/workflows/pipeline.md) for input layout, verification, and output details.

### Run Individual Stages

```bash
lung-wsi-validate-sources
lung-wsi-audit --mode recorded
lung-wsi-splits --output-dir ../lung-wsi-mil-outputs/new-splits

lung-wsi-pilot /external/pilot14 ../lung-wsi-mil-outputs/pilot14-new \
  --inventory metadata/dataset_inventory.csv \
  --selection-csv metadata/pilot14_selection.csv \
  --verify-source-md5

lung-wsi-verify-pilot ../lung-wsi-mil-outputs/pilot14-new \
  --verify-source-md5

lung-wsi-process /external/TCGA-LUSC ../lung-wsi-mil-outputs/cohort-new \
  --inventory metadata/dataset_inventory.csv \
  --workers 6 \
  --verify-source-md5

lung-wsi-extract --help
```

Commands accept `--help`. Existing `scripts/*.py` launchers remain available; importable implementations live in `lung_wsi_mil`. Older imports under `src.*` should be updated to `lung_wsi_mil.*`.

### Train and Evaluate AMIL

Validate a feature cache and configuration:

```bash
lung-wsi-experiment validate \
  --features /external/features/full-kimianet.h5 \
  --config configs/amil-reference.json
```

Run the experiment:

```bash
lung-wsi-experiment run \
  --features /external/features/full-kimianet.h5 \
  --config configs/amil-reference.json \
  --device cuda \
  --patch-root /external/TCGA_LUSC_HDF \
  --output ../lung-wsi-mil-outputs/amil-reference
```

Use `--device cpu` with the CPU runtime. `train` and `test` can also be run separately. With `--resume`, the runner verifies and reuses the same experiment and continues interrupted epochs.

The default experiment trains all 25 models, selects checkpoints using validation only, and evaluates one frozen primary model per seed. Validation and test use Original views only. Outputs are written outside Git.

For a complete software check without real data:

```bash
lung-wsi-experiment smoke \
  --output ../lung-wsi-mil-outputs/software-smoke
```

The smoke command creates synthetic inputs and exercises the stages. **Its metrics are not real TCGA results.**

See the [experiment protocol and server commands](docs/workflows/experiments.md) and the [reference configuration](configs/amil-reference.json).

### Calibrated uncertainty ensemble

Use the original-view configuration and patient-grouped splits. The example
assumes the reference inventory and official feature cache. Choose fresh paths
outside the checkout. The second command also accepts an existing matching
five-fold MC Dropout training run from `567a5d0`.

```bash
lung-wsi-experiment train --config configs/amil-noaug.json \
  --features /data/kimianet.h5 --dropout-rate 0.25 --mc-samples 30 \
  --device cuda --output /runs/model-y
python -m lung_wsi_mil.workflows.calibrated_ensemble \
  --run-dir /runs/model-y --output /runs/calibrated-y
```

**Y2** reuses the 25 validation-selected AMIL checkpoints. Each development
slide contributes one out-of-fold prediction. For each outer split, fit a
positive-slope sigmoid on the log odds of these MC means, with an L2 penalty
of 0.005 / 2 toward unit slope and zero bias. Fit entropy cutoffs to target
70%, 80% and 90% coverage. Freeze all five policies before test inference.

At test time, average 30 dropout draws per fold across five folds, then apply
the fitted sigmoid. The deterministic control disables dropout in the same
weights. The variance outputs separate average within-fold variance and
variance of the fold means on the original probability scale. Patches have
no localization labels. Their score maps are exploratory.

The design draws on [MC Dropout](https://proceedings.mlr.press/v48/gal16.html),
[deep ensembles](https://papers.nips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html),
[sigmoid calibration](https://proceedings.mlr.press/v70/guo17a.html) and
[uncertainty-based referral in digital pathology](https://pmc.ncbi.nlm.nih.gov/articles/PMC9630455/).
Fold members share training patients. Early stopping uses their validation data,
and single-fold validation scores may have a different distribution from ensemble
scores. An independent calibration cohort would strengthen the study.

Outputs include input hashes, calibration parameters, out-of-fold predictions,
raw test draws, patch maps, risk-coverage curves, predictions and per-seed metrics.
A test row represents one slide in one split. Never pool repeated rows as
independent patients.

### Internal comparison

Mean results over five held-out splits on 694 TCGA-LUSC slides follow.
Lower Brier score and area under the risk-coverage curve (AURC) are better.

| Model | AUROC | Brier | AURC |
| --- | ---: | ---: | ---: |
| A, original selected fold | 0.9783 | 0.0473 | 0.0172 |
| A, five folds | 0.9876 | 0.0401 | 0.0081 |
| Y, original selected MC fold | 0.9819 | 0.0535 | 0.0140 |
| Y, deterministic five folds | 0.9888 | 0.0382 | 0.0076 |
| Y, MC five folds | 0.9892 | 0.0378 | 0.0070 |
| Y2, calibrated MC five folds | 0.9892 | 0.0372 | 0.0073 |

At the 80% validation target, Y2 accepted 538 of 699 test observations and
made four errors among those accepted. Calibration improved mean Brier slightly
and raised AURC slightly. Evidence for an improvement over the deterministic
ensemble is limited. The splits were previously evaluated and require independent
external replication.

## Verification

```bash
LUNG_WSI_HISTORY_REVISION=eea648b2bbf2a9cf5d1a270facd6f9db8252c0e9..HEAD \
  python scripts/run_quality_checks.py
python -m build
```

The quality runner checks formatting, lint, compilation, tests, frozen sources, recorded audit replay, dependency consistency, commit policy for new commits, and whitespace.

By default, quality reports are written outside the repository to:

```text
../lung-wsi-mil-outputs/quality/
```

A plain `python -m pytest` discovers the portable tests under `tests/`. Real-data and device-specific acceptance checks are explicit.

### Real-data acceptance

```bash
python scripts/validate_amil.py \
  --pilot14-h5 /external/pilot14-kimianet.h5 \
  --output ../lung-wsi-mil-outputs/amil-validation.json
```

This check requires its input file and fails if the input is missing.

## Historical Results

The results below were reported for the inherited three-view AMIL workflow. See the [full-cohort run](docs/results/full-cohort-run-2026-11-03.md) and [supplementary evaluation](docs/results/all-fold-tests-2026-11-04.md) for inputs, selection, and provenance.

### Supplementary evaluation of all 25 models

The heatmap shows slide-level held-out AUROC for all 25 seed/fold combinations. An asterisk marks the **original validation-selected primary model for that seed**.

![Held-out slide-level AUROC of 25 frozen checkpoints, grouped by seed and fold](assets/heldout-auroc.svg)

<details>
<summary>Read the numeric AUROC table</summary>

| Seed | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| Seed 2 | 0.9956 | 0.9899 | **0.9960**\* | 0.9986 | 0.9865 |
| Seed 3 | 0.9756 | **0.9853**\* | 0.9874 | 0.9892 | 0.9948 |
| Seed 5 | **0.9754**\* | 0.9876 | 0.9895 | 0.9914 | 0.9788 |
| Seed 7 | 0.9791 | 0.9777 | 0.9938 | 0.9797 | **0.9736**\* |
| Seed 11 | **0.9398**\* | 0.9618 | 0.9494 | 0.9584 | 0.9510 |

</details>

The unweighted mean of the five starred, validation-selected held-out AUROC values is **0.9740**. This is the arithmetic mean of those five fold-level values, not a pooled AUROC.

**Evaluation protocol distinction:**
- The five starred models are the primary models selected using validation performance and reported in the full-cohort experiment.
- Testing all 25 frozen checkpoints is a separate supplementary, descriptive analysis; it should not be interpreted as replacing validation-based model selection.
- Validation and test evaluation use the **Original** view only.
- The full evaluation workflow also supports AUROC/AP reporting, patient-level bootstrap analysis, and reproducible PNG/SVG reports.

### Attention visualization

The example below is `Seed 2 / Fold 3 / Original` for slide `TCGA-85-6798-01A-01-BS1`.

![Original slide thumbnail, attention values over observed patches, and the patch-aligned overlay](assets/patch-attention.svg)

Attention values visualize the model's relative patch weighting. They are not, by themselves, proof of a specific histopathological finding or a clinical explanation.

## Limitations

Full-cohort reproduction requires the external feature cache or the source slides and official KimiaNet weights. The raw slide data, weights, and generated run artifacts are stored outside Git. The existing results are based on patient-grouped held-out splits within TCGA-LUSC. Prior results on these same splits informed the follow-up study. External-site validation remains open.

This repository describes a computational research workflow for TCGA-LUSC slide-level classification. Its intended use is research.

## Contributors

- **[karmooPA](https://github.com/karmooPA)** — original preprocessing, feature APIs, MIL data and splits, AMIL, and five-fold training with resumable checkpoints.
- **[mragetsars](https://github.com/mragetsars)** — cohort audit, augmentation, five-seed orchestration, final evaluation and attention, feature-cache provenance, and acceptance.

See [ownership evidence](docs/development/ownership.md) and [pipeline history](docs/development/pipeline-history.md) for the recorded contribution and execution history.

## License and Data Rights

The source code retains its original [MIT License](LICENSE). KimiaNet weights are subject to their separate upstream terms; see the AMIL guide for the applicable reference. Dataset access and use remain subject to the relevant TCGA/GDC data-use terms.
