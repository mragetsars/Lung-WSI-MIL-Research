# Model A — Final experiment

[Model overview](../../README.md) · [Example predictions](../examples/README.md) · [Study protocol](../research/protocol.md) · [Reproduction](../workflows/pipeline.md)

## Study design

How well can a single validation-selected attention model distinguish Tumor from Normal on unmodified slides? A learns from original patches and selects one attention head for each held-out split.

The [split inventory](splits.csv) and [fold counts](folds.csv) describe one experiment with five outer splits and five inner folds per split. All methods use the frozen cohort and the same 0.5 decision threshold.

## Training and validation

Train on original bags with binary cross-entropy, Adam at 0.0001 and two slides per batch. Select the best epoch in every fold, then choose one fold per split by validation AUROC and loss. The [epoch table](epochs.csv) covers all 545 optimization epochs across 25 fits. Each row in [checkpoints.csv](checkpoints.csv) identifies one fold’s best epoch, its validation metrics and the SHA-256 digests of the private checkpoint and history. `used_for_test` records whether that checkpoint contributes to the final score.

Training took 1,305.6 seconds and testing took 73.7 seconds on 13 December 2026.

## Held-out results

Clean test scores are unweighted means across five patient splits. SD describes variation across splits. The 699 decisions include **15 false positives** and **29 false negatives**.

| AUROC ± SD | Average precision | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9783 ± 0.0136 | 0.9745 | 93.69% | 91.70% | 95.69% | 0.0473 | 0.0172 |

| Seed | Slides | AUROC | AP | Accuracy | Sens. | Spec. | Brier | AURC | FP / FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 141 | 0.9859 | 0.9687 | 97.16% | 97.18% | 97.14% | 0.0273 | 0.0141 | 2 / 2 |
| 3 | 139 | 0.9843 | 0.9859 | 92.81% | 88.57% | 97.10% | 0.0479 | 0.0112 | 2 / 8 |
| 5 | 138 | 0.9815 | 0.9803 | 92.75% | 92.75% | 92.75% | 0.0453 | 0.0116 | 5 / 5 |
| 7 | 141 | 0.9857 | 0.9900 | 95.04% | 92.86% | 97.18% | 0.0355 | 0.0103 | 2 / 5 |
| 11 | 140 | 0.9543 | 0.9473 | 90.71% | 87.14% | 94.29% | 0.0802 | 0.0388 | 4 / 9 |

[Per-split scores](test.csv) · [Summary](summary.csv)

| Clean metric | Estimate | 95% patient interval |
| --- | ---: | ---: |
| AUROC | 0.9783 | [0.9624, 0.9905] |
| Brier score | 0.0473 | [0.0340, 0.0628] |
| Accuracy | 0.9369 | [0.9149, 0.9567] |
| AURC | 0.0172 | [0.0070, 0.0319] |

![Clean held-out AUROC by seed for Model A](test.svg)

## Model-specific analysis

| Seed | Selected fold | Epoch | Validation AUROC | Test AUROC | Test AUROC 95% CI |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5 | 9 | 0.9954 | 0.9859 | [0.9568, 1.0000] |
| 3 | 2 | 4 | 0.9980 | 0.9843 | [0.9631, 0.9990] |
| 5 | 1 | 6 | 0.9994 | 0.9815 | [0.9588, 0.9968] |
| 7 | 5 | 8 | 1.0000 | 0.9857 | [0.9625, 0.9994] |
| 11 | 4 | 19 | 1.0000 | 0.9543 | [0.9127, 0.9862] |

The [selection table](selection.csv) retains the original within-split test metrics and 1,000-draw patient intervals. Only the chosen checkpoint scored each outer test split. Seed 11 had the lowest AUROC and 13 errors. It remains in the estimate.

## Reading the metrics

- AUROC measures ranking across thresholds. AP is average precision. Sensitivity and specificity use Tumor as the positive class. `ba` averages those two rates.
- Brier score averages squared probability error. NLL uses natural logarithms and clipping to [10⁻⁷, 1 − 10⁻⁷]. ECE weights the absolute calibration gap in each of ten equal-width bins by its frequency.
- AURC integrates classification error over increasing coverage in order of increasing entropy, grouping ties. Smaller values indicate lower selective risk. `error_auc` ranks mistakes by entropy.
- [Intervals](intervals.csv) use 10,000 patient bootstrap samples with seed 54421. Each sampled patient has the same multiplicity across slides, splits and conditions. Metrics are computed inside each split and then averaged. Endpoints are the 2.5th and 97.5th percentiles. The estimates condition on the fitted models and have no multiplicity correction.

## Provenance and limitations

[Provenance](provenance.json) identifies the executed source, verified feature file, split hashes, training or evaluation manifests and runtime. [SHA256SUMS](SHA256SUMS) covers the public data and plot files. The report uses aggregate metrics derived from the recorded predictions. See the [verification procedure](../workflows/experiments.md).

The 699 test observations cover 466 distinct slides from 250 patients. Patients can recur across splits. The study is exploratory because these splits informed the research design. The results characterize the original images in this cohort. Attention weights have no lesion-level reference labels. External validation is still required.
