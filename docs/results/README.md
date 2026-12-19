# Model Y — Final experiment

[Model overview](../../README.md) · [Example predictions](../examples/README.md) · [Study protocol](../research/protocol.md) · [Reproduction](../workflows/pipeline.md)

## Study design

How reliably can predicted probabilities identify uncertain slides for review? Y combines five attention models with Monte Carlo dropout, calibrates their probabilities and flags high-entropy decisions for review.

The [split inventory](splits.csv) and [fold counts](folds.csv) describe one experiment with five outer splits and five inner folds per split. All methods use the frozen cohort and the same 0.5 decision threshold.

## Training and validation

Train original bags with 25% dropout and binary cross-entropy, Adam at 0.0001 and two slides per batch. Keep each fold’s best epoch. Fit calibration and entropy cutoffs on out-of-fold development predictions before testing. The [epoch table](epochs.csv) covers all 680 optimization epochs across 25 fits. Each row in [checkpoints.csv](checkpoints.csv) identifies one fold’s best epoch, its validation metrics and the SHA-256 digests of the private checkpoint and history. `used_for_test` records whether that checkpoint contributes to the final score.

Training on 13 December 2026 took 1,678.7 seconds. Calibration and testing on 15 December took 20.1 seconds and reused the same 25 checkpoints. The training fingerprint matches the evaluation parent.

## Held-out results

Clean test scores are unweighted means across five patient splits. SD describes variation across splits. The 699 decisions include **11 false positives** and **21 false negatives**.

| AUROC ± SD | Average precision | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9892 ± 0.0114 | 0.9906 | 95.42% | 93.99% | 96.84% | 0.0372 | 0.0073 |

| Seed | Slides | AUROC | AP | Accuracy | Sens. | Spec. | Brier | AURC | FP / FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 141 | 0.9990 | 0.9990 | 98.58% | 98.59% | 98.57% | 0.0167 | 0.0006 | 1 / 1 |
| 3 | 139 | 0.9928 | 0.9931 | 96.40% | 95.71% | 97.10% | 0.0341 | 0.0044 | 2 / 3 |
| 5 | 138 | 0.9956 | 0.9958 | 95.65% | 94.20% | 97.10% | 0.0298 | 0.0029 | 2 / 4 |
| 7 | 141 | 0.9885 | 0.9917 | 96.45% | 94.29% | 98.59% | 0.0316 | 0.0088 | 1 / 4 |
| 11 | 140 | 0.9700 | 0.9731 | 90.00% | 87.14% | 92.86% | 0.0739 | 0.0195 | 5 / 9 |

[Per-split scores](test.csv) · [Summary](summary.csv)

| Clean metric | Estimate | 95% patient interval |
| --- | ---: | ---: |
| AUROC | 0.9892 | [0.9809, 0.9956] |
| Brier score | 0.0372 | [0.0249, 0.0513] |
| Accuracy | 0.9542 | [0.9335, 0.9716] |
| AURC | 0.0073 | [0.0030, 0.0140] |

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

![Clean held-out AUROC by seed for Models A and Y](test.svg)

## Model-specific analysis

| Target | Method | Coverage | Accepted | Errors | False negatives | Referred | Accepted error rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 70% | A | 70.42% | 492 | 9 | 6 | 207 | 1.83% |
| 70% | Y | 63.67% | 445 | 2 | 2 | 254 | 0.50% |
| 80% | A | 80.13% | 560 | 10 | 6 | 139 | 1.78% |
| 80% | Y | 76.97% | 538 | 4 | 3 | 161 | 0.81% |
| 90% | A | 88.84% | 621 | 15 | 10 | 78 | 2.41% |
| 90% | Y | 90.71% | 634 | 11 | 9 | 65 | 1.76% |

The 80% target refers to validation coverage. Y referred 161 test observations including 28 of the 32 classification errors. Three of the four accepted errors were false negatives. The two rates above average the five split rates, while the counts sum observations. A's entropy cutoffs use its validation scores and were added for this analysis.

- [Validation](validation.csv) contains fold-level Monte Carlo scores before calibration. [Calibration](calibration.csv) records the positive slope, bias, entropy cutoff and achieved validation coverage for each target.
- [Policies](policies.csv) contains frozen-threshold outcomes. [Risk–coverage](risk-coverage.csv) ranks test scores by entropy at fixed retained fractions for descriptive analysis.
- [Reliability](reliability.csv) gives predicted and observed frequencies in populated bins. [Uncertainty](uncertainty.csv) separates correct predictions and errors. The total variance of the raw draws is the sum of within-fold and between-fold components.

![Error rates rise at high coverage. The curves describe entropy ranks, independently of the frozen referral thresholds.](comparison.svg)

## Reading the metrics

- AUROC measures ranking across thresholds. AP is average precision. Sensitivity and specificity use Tumor as the positive class. `ba` averages those two rates.
- Brier score averages squared probability error. NLL uses natural logarithms and clipping to [10⁻⁷, 1 − 10⁻⁷]. ECE weights the absolute calibration gap in each of ten equal-width bins by its frequency.
- AURC integrates classification error over increasing coverage in order of increasing entropy, grouping ties. Smaller values indicate lower selective risk. `error_auc` ranks mistakes by entropy.
- [Intervals](intervals.csv) use 10,000 patient bootstrap samples with seed 54421. Each sampled patient has the same multiplicity across slides, splits and conditions. Metrics are computed inside each split and then averaged. Endpoints are the 2.5th and 97.5th percentiles. The estimates condition on the fitted models and have no multiplicity correction.

## Provenance and limitations

[Provenance](provenance.json) identifies the executed source, verified feature file, split hashes, training or evaluation manifests and runtime. [SHA256SUMS](SHA256SUMS) covers the public data and plot files. The report uses aggregate metrics derived from the recorded predictions. See the [verification procedure](../workflows/experiments.md).

The 699 test observations cover 466 distinct slides from 250 patients. Patients can recur across splits. The study is exploratory because these splits informed the research design. Coverage on new data can differ from its target. The referral policy has no prospective clinical validation. External validation is still required.
