# Lung WSI MIL Research — Model Y

> Uncertainty and selective prediction for whole-slide tumor classification in TCGA-LUSC.

![Language](https://img.shields.io/badge/Language-Python-blue) ![Framework](https://img.shields.io/badge/Framework-PyTorch-orange) ![Dataset](https://img.shields.io/badge/Dataset-TCGA--LUSC-lightgrey) ![Model](https://img.shields.io/badge/Model-AMIL%20Y-blueviolet) ![Status](https://img.shields.io/badge/Status-Completed%20with%20Limitations-yellow)

## Overview

This repository contains **Lung WSI MIL Research**, a study of **attention-based multiple instance learning (AMIL)** for whole-slide images. Y combines five attention models with Monte Carlo dropout, calibrates their probabilities and flags high-entropy decisions for review.

[Study protocol](docs/research/protocol.md) · [Final report](docs/results/README.md) · [Documentation](docs/README.md)

## Project Objectives

How reliably can predicted probabilities identify uncertain slides for review?

## Methodology

### Dataset

[TCGA-LUSC](docs/data/dataset-audit.md) contains **694 slides from 373 patients** in this study, with 347 Tumor and 347 Normal labels. Normal samples are solid tissue from the same cancer cohort. All slides from one patient stay together within a split.

### Model design

Each slide is represented as a variable-length bag of frozen 1,024-dimensional **KimiaNet** patch embeddings. A 128-unit tanh network assigns attention weights. A weighted sum feeds the binary classifier. A tumor probability of at least 0.5 yields the Tumor label.

### Pipeline

| Stage | Model Y |
| --- | --- |
| Prepare | Tile tissue at 5× into 512 × 512 patches. Apply tissue and color filters, retaining 35,366 patches. |
| Encode | Extract and verify patch features, coordinates and slide identities. |
| Split | Hold out about 20% of patients for each seed (2, 3, 5, 7, 11). Split the remaining patients into five folds. |
| Train | Train original bags with 25% dropout and binary cross-entropy, Adam at 0.0001 and two slides per batch. |
| Validate | Keep each fold’s best epoch. Fit calibration and entropy cutoffs on out-of-fold development predictions before testing. |
| Test | Average 30 dropout draws from each of five heads, calibrate the mean and apply the frozen review thresholds. |
| Export | Calibrated tumor probability, class, entropy, within-fold and between-fold variance, and accept or refer decisions. |

The five seeds and 25 fits belong to **one experiment**. Training covered 680 epochs in total, with a 100-epoch cap and patience of 10 per fit.

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`metadata/`](metadata/) and [`splits/`](splits/) | Cohort inventory, provenance and patient partitions |
| [`configs/`](configs/) and [`requirements/`](requirements/) | Training settings and pinned dependencies |
| [`src/lung_wsi_mil/`](src/lung_wsi_mil/) | Preprocessing, feature extraction, AMIL, evaluation and [Model Y entry point](src/lung_wsi_mil/workflows/model_y.py) |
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
lung-wsi-model-y --features /data/full-kimianet.h5 \
  --device cuda --output /runs/model-y
```

## Verification

```bash
python -m pytest -q
python scripts/build_readme_figures.py
(cd docs/results && sha256sum -c SHA256SUMS)
```

The [verification guide](docs/workflows/experiments.md) separates software tests, artifact checks and replication with external data.

## Results

Clean test scores are unweighted means across five patient splits. SD describes variation across splits. The 699 decisions include **11 false positives** and **21 false negatives**.

| AUROC ± SD | Average precision | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9892 ± 0.0114 | 0.9906 | 95.42% | 93.99% | 96.84% | 0.0372 | 0.0073 |

At the 80% validation target, Y retained **76.97%** on average and made errors on **0.81%** of accepted cases, averaged across splits.

### Outputs

The model returns calibrated tumor probability, class, entropy, within-fold and between-fold variance, and accept or refer decisions. The repository includes [epoch histories](docs/results/epochs.csv), [checkpoint identities](docs/results/checkpoints.csv), [split metrics](docs/results/test.csv) and [run metadata](docs/results/provenance.json). Full prediction exports, source slides, caches and weights remain outside Git.

### Example predictions

**When should Y request a review?** The two slides show different outcomes for errors made by A. Each score is the whole-slide probability of Tumor. The outline marks the patch with the highest mean attention, shown in yellow on the map.

| Reference | Whole slide | Y attention | Top patch at 5× | Model A | Model Y |
| --- | :---: | :---: | :---: | --- | --- |
| **Tumor**<br>87 patches | <img src="docs/examples/tumor-slide.png" width="135" alt="Tumor slide with the top patch outlined"> | <img src="docs/examples/tumor-map.png" width="135" alt="Mean attention over the tumor slide"> | <img src="docs/examples/tumor-patch.png" width="135" alt="Original patch from the tumor slide"> | 33.51%<br>Normal · wrong | **92.92%**<br>Tumor<br>**Accept** |
| **Normal**<br>93 patches | <img src="docs/examples/normal-slide.png" width="135" alt="Normal slide with the top patch outlined"> | <img src="docs/examples/normal-map.png" width="135" alt="Mean attention over the normal slide"> | <img src="docs/examples/normal-patch.png" width="135" alt="Original patch from the normal slide"> | 99.53%<br>Tumor · wrong | **44.19%**<br>Normal<br>**Refer** |

Y accepted the correct Tumor label on the first slide. On the second, A assigned 99.53% to Tumor even though the reference was Normal. Y predicted Normal but requested review. Its entropy was **0.686 nats**, above the **0.299** cutoff set on validation data. This referral does not count as an accepted correction.

![The five fold means agree on Tumor for the first slide and disagree sharply for the second, with final A and Y scores below](docs/examples/paired.svg)

Each tick is one dropout prediction and each circle in the first five rows is a fold mean. Y calibrates the mean of all 150 predictions. We chose the slides after inspecting the outputs. Across **699** observations before referral, **15** labels were correct only for Y, **3** only for A and **29** wrong for both.

[Inspect the examples and source slides](docs/examples/README.md) · [Paired counts](docs/examples/paired.csv) · [All test splits](docs/results/test.csv)

## Comparison with Model A

Both methods scored the same test observations. Each change is **Y minus A**. Arrows mark the preferred direction. Rate differences and their intervals use percentage points (pp). Changes use unrounded scores. Intervals come from 10,000 paired patient bootstrap draws.

| Metric | A | Y | Change | 95% CI for change |
| --- | ---: | ---: | ---: | ---: |
| Clean AUROC ↑ | 0.9783 | 0.9892 | +0.0108 | [+0.0031, +0.0221] |
| Accuracy ↑ | 93.69% | 95.42% | +1.72 pp | [+0.57, +2.93] |
| Brier score ↓ | 0.0473 | 0.0372 | −0.0100 | [−0.0174, −0.0034] |
| AURC ↓ | 0.0172 | 0.0073 | −0.0099 | [−0.0205, −0.0028] |
| Accepted error rate ↓ | 1.78% | 0.81% | −0.97 pp | [−2.17, −0.07] |
| Observed coverage | 80.13% | 76.97% | −3.16 pp | [−5.74, −0.57] |

At the 80% target, Y accepted 538 observations with 4 errors. A accepted 560 with 10 errors under a post hoc entropy rule fitted on its validation predictions. Y referred 22 more observations, so the error rates reflect different coverage. The comparison includes the full ensemble and calibration procedure.

At **equal review volume**, each model retained the lowest-entropy 80% of each split, rounded to whole observations. A made **10 errors in 559** and Y made **4 in 559**. This [retrospective ranking](docs/results/risk-coverage.csv) matches counts across models. The selected slides can differ.

### Results by split

![Clean held-out AUROC by seed for Models A and Y](docs/results/test.svg)

[Detailed results](docs/results/README.md) · [Summary CSV](docs/results/summary.csv) · [Patient bootstrap intervals](docs/results/intervals.csv)

## Limitations

The 699 test observations cover 466 distinct slides from 250 patients. Patients can recur across splits. The study is exploratory because these splits informed the research design. Coverage on new data can differ from its target. The referral policy has no prospective clinical validation. External validation is still required.

## Contributors

- **[karmooPA](https://github.com/karmooPA)** developed the original preprocessing, feature interfaces, patient splits, AMIL and resumable training.
- **[mragetsars](https://github.com/mragetsars)** developed the cohort audit, augmentation, experiment orchestration, evaluation, visualization and feature provenance checks.

See the [contribution guide](.github/CONTRIBUTING.md) and [ownership record](docs/development/ownership.md).

## License and Data Rights

The examples use data generated by the [TCGA Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga). The source code uses the [MIT License](LICENSE). TCGA/GDC data and [KimiaNet weights](docs/workflows/amil-validation.md#genuine-kimianet-weights) remain subject to their respective access and usage terms.
