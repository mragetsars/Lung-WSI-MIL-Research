# Lung WSI MIL Research — Model X

> Robustness under image perturbations for whole-slide tumor classification in TCGA-LUSC.

![Language](https://img.shields.io/badge/Language-Python-blue) ![Framework](https://img.shields.io/badge/Framework-PyTorch-orange) ![Dataset](https://img.shields.io/badge/Dataset-TCGA--LUSC-lightgrey) ![Model](https://img.shields.io/badge/Model-AMIL%20X-blueviolet) ![Status](https://img.shields.io/badge/Status-Completed%20with%20Limitations-yellow)

## Overview

This repository contains **Lung WSI MIL Research**, a study of **attention-based multiple instance learning (AMIL)** for whole-slide images. X trains on four aligned views of each slide. Five fold models average their probabilities for one input view at a time.

[Study protocol](docs/research/protocol.md) · [Final report](docs/results/README.md) · [Documentation](docs/README.md)

## Project Objectives

How well does the classifier retain discrimination when stain, focus, compression or image noise changes?

## Methodology

### Dataset

[TCGA-LUSC](docs/data/dataset-audit.md) contains **694 slides from 373 patients** in this study, with 347 Tumor and 347 Normal labels. Normal samples are solid tissue from the same cancer cohort. All slides from one patient stay together within a split.

### Model design

Each slide is represented as a variable-length bag of frozen 1,024-dimensional **KimiaNet** patch embeddings. A 128-unit tanh network assigns attention weights. A weighted sum feeds the binary classifier. A tumor probability of at least 0.5 yields the Tumor label.

### Pipeline

| Stage | Model X |
| --- | --- |
| Prepare | Tile tissue at 5× into 512 × 512 patches. Apply tissue and color filters, retaining 35,366 patches. |
| Encode | Extract and verify patch features, coordinates and slide identities. |
| Split | Hold out about 20% of patients for each seed (2, 3, 5, 7, 11). Split the remaining patients into five folds. |
| Train | Train with clean, stain, defocus and JPEG bags. Use weighted binary cross-entropy plus a consistency penalty, AdamW at 0.0006 and 16 slides per batch. |
| Validate | Select each fold’s best epoch on unmodified validation slides. Keep all five heads per split. |
| Test | Score the clean slide and 12 fixed perturbations separately. Average five probabilities within each condition. |
| Export | Tumor probability, class and attention per condition, plus changes in AUROC, probability and classification. |

The five seeds and 25 fits belong to **one experiment**. Training covered 589 epochs in total, with a 100-epoch cap and patience of 10 per fit.

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`metadata/`](metadata/) and [`splits/`](splits/) | Cohort inventory, provenance and patient partitions |
| [`configs/`](configs/) and [`requirements/`](requirements/) | Training settings and pinned dependencies |
| [`src/lung_wsi_mil/`](src/lung_wsi_mil/) | Preprocessing, feature extraction, AMIL, evaluation and [Model X entry point](src/lung_wsi_mil/workflows/model_x.py) |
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

For the recorded GPU setup, follow the [CUDA installation guide](docs/workflows/amil-validation.md#environment). Supply a [verified feature file](docs/workflows/pipeline.md) and a fresh external output path. Model X also needs [12 aligned feature caches](docs/research/protocol.md#prepare-the-cache). Replace `cuda` with `cpu` for CPU execution.

```bash
lung-wsi-model-x --features /data/full-kimianet.h5 --cache /data/conditions \
  --device cuda --output /runs/model-x
```

## Verification

```bash
python -m pytest -q
python scripts/build_readme_figures.py
(cd docs/results && sha256sum -c SHA256SUMS)
```

The [verification guide](docs/workflows/experiments.md) separates software tests, artifact checks and replication with external data.

## Results

Clean test scores are unweighted means across five patient splits. SD describes variation across splits. The 699 decisions include **10 false positives** and **22 false negatives**.

| AUROC ± SD | Average precision | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9911 ± 0.0075 | 0.9917 | 95.42% | 93.71% | 97.14% | 0.0354 | 0.0059 |

Mean AUROC was **0.9864** over 12 perturbations. RGB noise was the only family absent from training.

### Outputs

The model returns tumor probability, class and attention per condition, plus changes in AUROC, probability and classification. The repository includes [epoch histories](docs/results/epochs.csv), [checkpoint identities](docs/results/checkpoints.csv), [split metrics](docs/results/test.csv) and [run metadata](docs/results/provenance.json). Full prediction exports, source slides, caches and weights remain outside Git.

### Example predictions

**Can X keep the right label when the image changes?** Both models correctly classified the two original slides. Each arrow shows the whole-slide tumor probability before and after the same change to the input. The outline locates the patch shown at 5×.

| Reference | Whole slide | Original patch | Altered patch | Model A | Model X |
| --- | :---: | :---: | :---: | --- | --- |
| **Tumor**<br>24 patches | <img src="docs/examples/tumor-slide.png" width="135" alt="Tumor slide with the top patch outlined"> | <img src="docs/examples/tumor-patch.png" width="135" alt="Original patch from the tumor slide"> | <img src="docs/examples/tumor-stain-3.png" width="135" alt="Same patch after H&E shift"><br>H&E shift | 94.81% → **10.58%**<br>Normal · wrong | 99.19% → **94.71%**<br>Tumor · correct |
| **Normal**<br>60 patches | <img src="docs/examples/normal-slide.png" width="135" alt="Normal slide with the top patch outlined"> | <img src="docs/examples/normal-patch.png" width="135" alt="Original patch from the normal slide"> | <img src="docs/examples/normal-defocus-3.png" width="135" alt="Same patch after local blur"><br>Local blur | 5.15% → **89.77%**<br>Tumor · wrong | 4.93% → **7.07%**<br>Normal · correct |

After the stain change, A missed the tumor. With local blur, A flagged normal tissue as tumor. X stayed on the correct side of 50% in both cases. Each row below starts from the original slide, so the effects do not accumulate.

![Slide probabilities for A and X on original images and after stain shift, blur, JPEG compression and noise](docs/examples/paired.svg)

We selected these examples after reviewing the predictions. Of 699 test observations, **646** were originally correct for both models. With severe stain change, **68** stayed correct only for X and **7** only for A. With severe blur the counts were **32** and **4**. Results were much closer under severe noise (31 and 27).

[Inspect the examples and source slides](docs/examples/README.md) · [Paired counts](docs/examples/paired.csv) · [All test splits](docs/results/test.csv)

## Comparison with Model A

Both methods scored the same test observations. Each change is **X minus A**. Arrows mark the preferred direction. Rate differences and their intervals use percentage points (pp). Changes use unrounded scores. Intervals come from 10,000 paired patient bootstrap draws.

| Metric | A | X | Change | 95% CI for change |
| --- | ---: | ---: | ---: | ---: |
| Clean AUROC ↑ | 0.9783 | 0.9911 | +0.0128 | [+0.0026, +0.0263] |
| Accuracy ↑ | 93.69% | 95.42% | +1.73 pp | [+0.18, +3.30] |
| Brier score ↓ | 0.0473 | 0.0354 | −0.0118 | [−0.0232, −0.0010] |
| AURC ↓ | 0.0172 | 0.0059 | −0.0113 | [−0.0242, −0.0019] |
| Perturbed AUROC ↑ | 0.9492 | 0.9864 | +0.0372 | [+0.0270, +0.0497] |

X gained 0.0372 AUROC across 12 perturbations. Its average loss from clean to perturbed slides was 0.0047, compared with 0.0291 for A. The largest gain was under JPEG compression. The comparison includes both training changes and fold averaging.

### What explains the gain?

The [supplementary experiments](docs/research/robustness/README.md) separate fold averaging, training settings, perturbed views and consistency. The reduction in AUROC loss fell from **0.0244** across all 12 conditions to **0.0076** [0.0020, 0.0130] after excluding JPEG from evaluation. Adding perturbed views accounted for the largest step. The interval for the additional reduction from consistency included zero.

We also retrained with one perturbation family omitted at a time and evaluated the frozen models under gamma darkening and horizontal blur. Under horizontal blur, X retained 0.9194 AUROC but specificity fell to 61.6%. These exploratory tests use the same patients and are separate from the primary benchmark.

### Results by split

![Clean held-out AUROC by seed for Models A and X](docs/results/test.svg)

[Detailed results](docs/results/README.md) · [Summary CSV](docs/results/summary.csv) · [Patient bootstrap intervals](docs/results/intervals.csv)

## Limitations

The 699 test observations cover 466 distinct slides from 250 patients. Patients can recur across splits. The study is exploratory because these splits informed the research design. Synthetic perturbations cover one fixed draw per slide. They cannot establish scanner or site generalization. External validation is still required.

## Contributors

- **[karmooPA](https://github.com/karmooPA)** developed the original preprocessing, feature interfaces, patient splits, AMIL and resumable training.
- **[mragetsars](https://github.com/mragetsars)** developed the cohort audit, augmentation, experiment orchestration, evaluation, visualization and feature provenance checks.

See the [contribution guide](.github/CONTRIBUTING.md) and [ownership record](docs/development/ownership.md).

## License and Data Rights

The examples use data generated by the [TCGA Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga). The source code uses the [MIT License](LICENSE). TCGA/GDC data and [KimiaNet weights](docs/workflows/amil-validation.md#genuine-kimianet-weights) remain subject to their respective access and usage terms.
