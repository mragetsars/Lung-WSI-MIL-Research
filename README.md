# Lung WSI MIL Research — Model Y

> Calibrated uncertainty and referral for TCGA-LUSC whole-slide tumor classification.

![Python and PyTorch · Research in progress](assets/project-status.svg)

## Overview

This repository contains **Lung WSI MIL Research**, a study of attention-based multiple instance learning (AMIL) for classifying lung tissue as Tumor or Normal. This branch implements **Model Y**.

Five AMIL heads each produce 30 stochastic predictions per slide. An out-of-fold sigmoid calibrates the average. Validation entropy cutoffs define which slides to retain at three target coverages.

At a validation target of 80% coverage, **Y retained 538 of 699 test observations**. Four retained predictions were wrong, including three false negatives. The remaining 161 observations contained 28 of the 32 errors.

[Read the experiment report](docs/results/2026-12-15/README.md) · [View the summary table](docs/results/2026-12-15/summary.csv) · [Reproduce the protocol](docs/development/model-y-uncertainty.md)

![Risk at equal ranking budgets and observed coverage for validation-selected thresholds](docs/results/2026-12-15/figure.png)

## Project Objectives

| Model | Study question | Report |
| --- | --- | --- |
| [A · Baseline](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline) | How well does original-view AMIL discriminate between the two classes? | [Baseline and comparison](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline/docs/results/2026-12-15) |
| [X · Robustness](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-X-Robustness-Enhanced) | How much does discrimination change when image quality degrades? | [Severity analysis](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-X-Robustness-Enhanced/docs/results/2026-12-15) |
| [Y · Uncertainty](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-Y-Uncertainty-Aware) | How many errors remain when high-uncertainty predictions are referred? | [Calibration and referral](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-Y-Uncertainty-Aware/docs/results/2026-12-15) |

The project builds on [Tumor-Detection](https://github.com/karmooPA/Tumor-Detection) at `eea648b2`. The reserved integration branch is outside this comparison.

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
| Evaluation design | 5 outer seeds × 5 inner folds per training arm |

Some patients contribute both Normal and Tumor tissue. **All slides and all derived views from a patient are kept in the same data partition** to prevent patient-level leakage.

### End-to-end Pipeline

The inherited pipeline below shows how the shared feature cache was prepared. The branch-specific command below determines which views enter training.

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

Further reading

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

### Run Model Y

Install the project from this branch. Use a fresh directory outside the checkout and substitute your verified 694-slide KimiaNet HDF5. The recorded runs used CUDA. Use `--device cpu` with the CPU wheels above for a fresh CPU run. The two environments can yield different numerical results.

```bash
lung-wsi-model-y --features /data/full-kimianet.h5 \
  --device cuda --output /runs/model-y
```

The command trains the 25 [dropout heads](configs/model-y.json) in `/runs/model-y-training`, then fits calibration and referral policies before scoring any test split. For new runs on this revision, supply a compatible frozen training directory with `--training` in place of `--features` and `--device` to repeat the second stage. The [replay guide](docs/development/model-y-uncertainty.md#archived-weights) identifies the exact checkout for the December weights.

See the [model protocol](docs/development/model-y-uncertainty.md) for input requirements. For upstream processing, follow the [pipeline guide](docs/workflows/pipeline.md), [dataset audit](docs/data/dataset-audit.md) and [feature extraction instructions](docs/workflows/experiments.md#inputs-and-preflight). The general pipeline's augmented reference settings describe an earlier experiment.

A software smoke test runs with generated inputs and produces no cohort performance estimates.

```bash
lung-wsi-experiment smoke --no-augmentation --epochs 1 --output ../smoke-y
```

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

## Results

These **artifact-derived** results come from the December 2026 server experiments. Scores are unweighted means across five held-out patient splits. SD describes variation across splits. The decision threshold is 0.5.

| Method | AUROC ± SD | AP | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.9783 ± 0.0136 | 0.9745 | 0.9369 | 0.9170 | 0.9569 | 0.0473 | 0.0172 |
| A5 control | 0.9876 ± 0.0125 | 0.9890 | 0.9513 | 0.9427 | 0.9598 | 0.0401 | 0.0081 |
| DET5 control | 0.9888 ± 0.0118 | 0.9902 | 0.9528 | 0.9399 | 0.9656 | 0.0382 | 0.0076 |
| MC5 control | 0.9892 ± 0.0114 | 0.9906 | 0.9528 | 0.9399 | 0.9656 | 0.0378 | 0.0070 |
| Y | 0.9892 ± 0.0114 | 0.9906 | 0.9542 | 0.9399 | 0.9684 | 0.0372 | 0.0073 |

[Full results and confidence intervals](docs/results/2026-12-15/README.md) · [Per-seed metrics](docs/results/2026-12-15/clean.csv) · [Training history](docs/results/2026-12-15/epochs.csv) · [Run fingerprints](docs/results/2026-12-15/provenance.json)

A5 averages the five A checkpoints per split. Other controls isolate specific training or inference choices. The [November report](docs/results/full-cohort-run-2026-11-03.md) and [25-checkpoint supplement](docs/results/all-fold-tests-2026-11-04.md) describe the earlier augmented reference. Its 0.9740 AUROC belongs to that experiment.

## Limitations

The 699 held-out observations cover 466 distinct slides from 250 patients. Patients may recur across outer splits. Previous results on these splits informed the follow-up design, so the comparisons are exploratory. External-site performance and clinical use remain unvalidated. Attention maps have no patch-level reference labels here.

Full replication requires authorized external features or source slides and official KimiaNet weights. This repository publishes aggregate evidence. Slide predictions, trained weights, image caches and private logs stay outside Git.

## Contributors

- **[karmooPA](https://github.com/karmooPA)** — original preprocessing, feature APIs, MIL data and splits, AMIL, and five-fold training with resumable checkpoints.
- **[mragetsars](https://github.com/mragetsars)** — cohort audit, augmentation, five-seed orchestration, final evaluation and attention, feature-cache provenance, and acceptance.

See [ownership evidence](docs/development/ownership.md) and [pipeline history](docs/development/pipeline-history.md) for the recorded contribution and execution history.

## License and Data Rights

The source code retains its original [MIT License](LICENSE). KimiaNet weights are subject to their separate upstream terms. See the [AMIL guide](docs/workflows/amil-validation.md). Dataset access and use remain subject to the relevant TCGA/GDC data-use terms.
