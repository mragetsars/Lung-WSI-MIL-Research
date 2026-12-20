# Model X — Final experiment

[Model overview](../../README.md) · [Example predictions](../examples/README.md) · [Study protocol](../research/protocol.md) · [Reproduction](../workflows/pipeline.md)

## Study design

How well does the classifier retain discrimination when stain, focus, compression or image noise changes? X trains on four aligned views of each slide. Five fold models average their probabilities for one input view at a time.

The [split inventory](splits.csv) and [fold counts](folds.csv) describe one experiment with five outer splits and five inner folds per split. All methods use the frozen cohort and the same 0.5 decision threshold.

## Training and validation

Train with clean, stain, defocus and JPEG bags. Use weighted binary cross-entropy plus a consistency penalty, AdamW at 0.0006 and 16 slides per batch. Select each fold’s best epoch on unmodified validation slides. Keep all five heads per split. The [epoch table](epochs.csv) covers all 589 optimization epochs across 25 fits. Each row in [checkpoints.csv](checkpoints.csv) identifies one fold’s best epoch, its validation metrics and the SHA-256 digests of the private checkpoint and history. `used_for_test` records whether that checkpoint contributes to the final score.

The 15 December 2026 job took 216.5 seconds including verification and evaluation. This is shared job time. Cache generation and baseline training occurred separately.

## Held-out results

Clean test scores are unweighted means across five patient splits. SD describes variation across splits. The 699 decisions include **10 false positives** and **22 false negatives**.

| AUROC ± SD | Average precision | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9911 ± 0.0075 | 0.9917 | 95.42% | 93.71% | 97.14% | 0.0354 | 0.0059 |

| Seed | Slides | AUROC | AP | Accuracy | Sens. | Spec. | Brier | AURC | FP / FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 141 | 0.9972 | 0.9972 | 97.16% | 98.59% | 95.71% | 0.0224 | 0.0015 | 3 / 1 |
| 3 | 139 | 0.9919 | 0.9928 | 94.24% | 91.43% | 97.10% | 0.0369 | 0.0053 | 2 / 6 |
| 5 | 138 | 0.9931 | 0.9942 | 97.10% | 95.65% | 98.55% | 0.0286 | 0.0054 | 1 / 3 |
| 7 | 141 | 0.9954 | 0.9955 | 95.74% | 94.29% | 97.18% | 0.0303 | 0.0030 | 2 / 4 |
| 11 | 140 | 0.9782 | 0.9788 | 92.86% | 88.57% | 97.14% | 0.0588 | 0.0143 | 2 / 8 |

[Per-split scores](test.csv) · [Summary](summary.csv)

| Clean metric | Estimate | 95% patient interval |
| --- | ---: | ---: |
| AUROC | 0.9911 | [0.9845, 0.9961] |
| Brier score | 0.0354 | [0.0227, 0.0505] |
| Accuracy | 0.9542 | [0.9327, 0.9726] |
| AURC | 0.0059 | [0.0028, 0.0109] |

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

![Clean held-out AUROC by seed for Models A and X](test.svg)

## Model-specific analysis

| Perturbation | A AUROC | X AUROC | Change | Paired 95% CI | X label flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| H&E gain | 0.9650 | 0.9897 | +0.0247 | [+0.0150, +0.0366] | 2.19% |
| Local defocus | 0.9696 | 0.9892 | +0.0196 | [+0.0072, +0.0351] | 1.38% |
| JPEG compression | 0.8935 | 0.9812 | +0.0877 | [+0.0657, +0.1106] | 5.00% |
| RGB noise | 0.9689 | 0.9856 | +0.0167 | [+0.0063, +0.0307] | 6.43% |
| All 12 conditions | 0.9492 | 0.9864 | +0.0372 | [+0.0270, +0.0497] | 3.75% |

Each family averages three severities. The drop in AUROC from clean to perturbed inputs was smaller for X by 0.0244 [0.0165, 0.0319]. The corresponding intervals for noise and defocus alone include zero. At JPEG quality 30, specificity was 85.1% for X and 9.8% for A.

[Condition metrics](stress.csv) cover 5 splits × 12 perturbations × 2 methods. The clean input appears in [test.csv](test.csv). Each method contributes 9,087 slide–condition observations including clean slides. `shift` is the mean absolute probability change, `flips` the fraction changing class and `new_errors` the fraction of all decisions changing from correct to incorrect. For X, `attention_tv` measures total variation in attention weights and `overlap` measures the fraction of shared top-ten patches. Blank A fields mean those diagnostics were unavailable in this export.

![X retains higher AUROC across all twelve conditions. The largest gap occurs at JPEG level 3.](comparison.svg)

See the [supplementary analysis](../research/robustness/README.md) for matched controls, retraining with individual families excluded, additional pixel transformations and errors by class.

## Reading the metrics

- AUROC measures ranking across thresholds. AP is average precision. Sensitivity and specificity use Tumor as the positive class. `ba` averages those two rates.
- Brier score averages squared probability error. NLL uses natural logarithms and clipping to [10⁻⁷, 1 − 10⁻⁷]. ECE weights the absolute calibration gap in each of ten equal-width bins by its frequency.
- AURC integrates classification error over increasing coverage in order of increasing entropy, grouping ties. Smaller values indicate lower selective risk. `error_auc` ranks mistakes by entropy.
- [Intervals](intervals.csv) use 10,000 patient bootstrap samples with seed 54421. Each sampled patient has the same multiplicity across slides, splits and conditions. Metrics are computed inside each split and then averaged. Endpoints are the 2.5th and 97.5th percentiles. The estimates condition on the fitted models and have no multiplicity correction.

## Provenance and limitations

[Provenance](provenance.json) identifies the executed source, verified feature file, split hashes, training or evaluation manifests and runtime. [SHA256SUMS](SHA256SUMS) covers the public data and plot files. The report uses aggregate metrics derived from the recorded predictions. See the [verification procedure](../workflows/experiments.md).

The 699 test observations cover 466 distinct slides from 250 patients. Patients can recur across splits. The study is exploratory because these splits informed the research design. Synthetic perturbations cover one fixed draw per slide. They cannot establish scanner or site generalization. External validation is still required.
