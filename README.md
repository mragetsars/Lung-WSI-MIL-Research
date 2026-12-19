# Lung WSI MIL Research — Model A

> Original-view baseline for whole-slide tumor classification in TCGA-LUSC.

![Language](https://img.shields.io/badge/Language-Python-blue) ![Framework](https://img.shields.io/badge/Framework-PyTorch-orange) ![Dataset](https://img.shields.io/badge/Dataset-TCGA--LUSC-lightgrey) ![Model](https://img.shields.io/badge/Model-AMIL%20A-blueviolet) ![Status](https://img.shields.io/badge/Status-Completed%20with%20Limitations-yellow)

## Overview

This repository contains **Lung WSI MIL Research**, a study of **attention-based multiple instance learning (AMIL)** for whole-slide images. A learns from original patches and selects one attention head for each held-out split.

[Study protocol](docs/research/protocol.md) · [Final report](docs/results/README.md) · [Documentation](docs/README.md)

## Project Objectives

How well can a single validation-selected attention model distinguish Tumor from Normal on unmodified slides?

## Methodology

### Dataset

[TCGA-LUSC](docs/data/dataset-audit.md) contains **694 slides from 373 patients** in this study, with 347 Tumor and 347 Normal labels. Normal samples are solid tissue from the same cancer cohort. All slides from one patient stay together within a split.

### Model design

Each slide is represented as a variable-length bag of frozen 1,024-dimensional **KimiaNet** patch embeddings. A 128-unit tanh network assigns attention weights. A weighted sum feeds the binary classifier. A tumor probability of at least 0.5 yields the Tumor label.

### Pipeline

| Stage | Model A |
| --- | --- |
| Prepare | Tile tissue at 5× into 512 × 512 patches. Apply tissue and color filters, retaining 35,366 patches. |
| Encode | Extract and verify patch features, coordinates and slide identities. |
| Split | Hold out about 20% of patients for each seed (2, 3, 5, 7, 11). Split the remaining patients into five folds. |
| Train | Train on original bags with binary cross-entropy, Adam at 0.0001 and two slides per batch. |
| Validate | Select the best epoch in every fold, then choose one fold per split by validation AUROC and loss. |
| Test | Score each held-out slide once with its selected head. |
| Export | Tumor probability, class, patch attention, ROC and precision–recall curves, and confusion counts. |

The five seeds and 25 fits belong to **one experiment**. Training covered 545 epochs in total, with a 100-epoch cap and patience of 10 per fit.

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`metadata/`](metadata/) and [`splits/`](splits/) | Cohort inventory, provenance and patient partitions |
| [`configs/`](configs/) and [`requirements/`](requirements/) | Training settings and pinned dependencies |
| [`src/lung_wsi_mil/`](src/lung_wsi_mil/) | Preprocessing, feature extraction, AMIL, evaluation and [Model A entry point](src/lung_wsi_mil/workflows/model_a.py) |
| [`scripts/`](scripts/) and [`tests/`](tests/) | Repository tools, checks and regression tests |
| [`docs/`](docs/README.md) | Architecture, input preparation, protocol and final results |

## Setup & Usage

Use Python 3.12 from this branch’s checkout. For a CPU environment on Linux or WSL, run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

For the recorded GPU setup, follow the [CUDA installation guide](docs/workflows/amil-validation.md#environment). Supply a [verified feature file](docs/workflows/pipeline.md) and a fresh external output path. Replace `cuda` with `cpu` for CPU execution.

```bash
lung-wsi-model-a --features /data/full-kimianet.h5 \
  --device cuda --output /runs/model-a
```

## Verification

```bash
python -m pytest -q
python scripts/build_readme_figures.py
(cd docs/results && sha256sum -c SHA256SUMS)
```

The [verification guide](docs/workflows/experiments.md) separates software tests, artifact checks and replication with external data.

## Results

Clean test scores are unweighted means across five patient splits. SD describes variation across splits. The 699 decisions include **15 false positives** and **29 false negatives**.

| AUROC ± SD | Average precision | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9783 ± 0.0136 | 0.9745 | 93.69% | 91.70% | 95.69% | 0.0473 | 0.0172 |

Seed 11 had the lowest AUROC (0.9543). The [selection table](docs/results/selection.csv) identifies the fold and epoch used for each split.

### Outputs

The model returns tumor probability, class, patch attention, ROC and precision–recall curves, and confusion counts. The repository includes [epoch histories](docs/results/epochs.csv), [checkpoint identities](docs/results/checkpoints.csv), [split metrics](docs/results/test.csv) and [run metadata](docs/results/provenance.json). Full prediction exports, source slides, caches and weights remain outside Git.

### Example predictions

These two slides come from the same held-out split (seed 2) in all three model guides. The outline marks the highest-weight patch, shown at right. Yellow marks the largest attention weight within each slide. Attention describes patch weighting and does not delineate tumor tissue.

| Reference | Whole slide | Patch attention | Top patch at 5× | Model A output |
| --- | :---: | :---: | :---: | --- |
| **Tumor**<br>59 patches | <img src="docs/examples/tumor-slide.png" width="175" alt="Tumor slide with the highest-weight patch outlined"> | <img src="docs/examples/tumor-map.png" width="175" alt="Model A attention over 59 patches"> | <img src="docs/examples/tumor-patch.png" width="175" alt="Original 512 by 512 patch with the largest weight"> | **Tumor**<br>P(Tumor) 90.44%<br>P(Normal) 9.56% |
| **Normal**<br>71 patches | <img src="docs/examples/normal-slide.png" width="175" alt="Normal slide with the highest-weight patch outlined"> | <img src="docs/examples/normal-map.png" width="175" alt="Model A attention over 71 patches"> | <img src="docs/examples/normal-patch.png" width="175" alt="Original 512 by 512 patch with the largest weight"> | **Normal**<br>P(Tumor) 26.78%<br>P(Normal) 73.22% |

The normal slide receives a 26.78% tumor probability. At the 50% threshold the model predicts **Normal**. The highest-weight patch accounts for 13.23% of total attention on this slide.

[Inspect the examples and source slides](docs/examples/README.md) · [All test splits](docs/results/test.csv)

### Results by split

![Clean held-out AUROC by seed for Model A](docs/results/test.svg)

[Detailed results](docs/results/README.md) · [Summary CSV](docs/results/summary.csv) · [Patient bootstrap intervals](docs/results/intervals.csv)

## Limitations

The 699 test observations cover 466 distinct slides from 250 patients. Patients can recur across splits. The study is exploratory because these splits informed the research design. The results characterize the original images in this cohort. Attention weights have no lesion-level reference labels. External validation is still required.

## Contributors

- **[karmooPA](https://github.com/karmooPA)** developed the original preprocessing, feature interfaces, patient splits, AMIL and resumable training.
- **[mragetsars](https://github.com/mragetsars)** developed the cohort audit, augmentation, experiment orchestration, evaluation, visualization and feature provenance checks.

See the [contribution guide](.github/CONTRIBUTING.md) and [ownership record](docs/development/ownership.md).

## License and Data Rights

The examples use data generated by the [TCGA Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga). The source code uses the [MIT License](LICENSE). TCGA/GDC data and [KimiaNet weights](docs/workflows/amil-validation.md#genuine-kimianet-weights) remain subject to their respective access and usage terms.
