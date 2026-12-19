# Model A — Original-view baseline

[A and paired comparison](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline/docs/results/2026-12-15) · [X robustness](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-X-Robustness-Enhanced/docs/results/2026-12-15) · [Y uncertainty](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-Y-Uncertainty-Aware/docs/results/2026-12-15)

**TCGA-LUSC · 13–15 December 2026 · Internal repeated-split evaluation**

The baseline reached **0.9783 AUROC** on clean slides. Averaging the same five fold checkpoints per split raised AUROC to **0.9876**. This control helps separate the effect of ensembling from the changes in X and Y.

![Clean AUROC and Brier means with patient bootstrap intervals for A, the A5 control, X and Y](figure.png)

## Clean-slide results

| Method | AUROC ± SD | AP | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.9783 ± 0.0136 | 0.9745 | 0.9369 | 0.9170 | 0.9569 | 0.0473 | 0.0172 |
| A5 control | 0.9876 ± 0.0125 | 0.9890 | 0.9513 | 0.9427 | 0.9598 | 0.0401 | 0.0081 |
| X | 0.9911 ± 0.0075 | 0.9917 | 0.9542 | 0.9371 | 0.9714 | 0.0354 | 0.0059 |
| Y | 0.9892 ± 0.0114 | 0.9906 | 0.9542 | 0.9399 | 0.9684 | 0.0372 | 0.0073 |

A is the validation-selected original-view baseline. A5 is a control averaging its five fold probabilities within each split. All methods use a 0.5 classification threshold. Higher AUROC and average precision (AP) indicate better ranking. Lower Brier and area under the risk–coverage curve (AURC) indicate smaller probability errors and lower selective risk, respectively.

### Model A by outer seed

| Seed | Slides | AUROC | AP | Accuracy | Sens. | Spec. | Brier | AURC | FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 141 | 0.9859 | 0.9687 | 0.9716 | 0.9718 | 0.9714 | 0.0273 | 0.0141 | 2 / 2 |
| 3 | 139 | 0.9843 | 0.9859 | 0.9281 | 0.8857 | 0.9710 | 0.0479 | 0.0112 | 2 / 8 |
| 5 | 138 | 0.9815 | 0.9803 | 0.9275 | 0.9275 | 0.9275 | 0.0453 | 0.0116 | 5 / 5 |
| 7 | 141 | 0.9857 | 0.9900 | 0.9504 | 0.9286 | 0.9718 | 0.0355 | 0.0103 | 2 / 5 |
| 11 | 140 | 0.9543 | 0.9473 | 0.9071 | 0.8714 | 0.9429 | 0.0802 | 0.0388 | 4 / 9 |

## What the baseline measures

Each slide is a bag of 1,024-dimensional frozen KimiaNet embeddings. A 128-unit tanh network produces attention scores. Softmax weights pool the patches into one vector for a binary classifier. Training uses only the Original view. Augmented features in the HDF5 cache never enter this optimizer.

The 25 fits used Adam at 0.0001, weight decay 0.00001, two slides per batch and binary cross-entropy. The cap was 100 epochs with patience 10 and a progress tolerance of 0.0001. Validation AUROC selected the checkpoint and fold, with loss resolving ties. The run logged **545 epochs** and took 1,305.6 seconds for training and 73.7 seconds for primary testing.

| Seed | Dev slides | Test patients | Tumor / Normal | Fold | Epoch | Val AUROC | Test AUROC | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 553 | 74 | 71 / 70 | 5 | 9 | 0.9954 | 0.9859 | [0.9568, 1.0000] |
| 3 | 555 | 79 | 70 / 69 | 2 | 4 | 0.9980 | 0.9843 | [0.9631, 0.9990] |
| 5 | 556 | 71 | 69 / 69 | 1 | 6 | 0.9994 | 0.9815 | [0.9588, 0.9968] |
| 7 | 553 | 73 | 70 / 71 | 5 | 8 | 1.0000 | 0.9857 | [0.9625, 0.9994] |
| 11 | 554 | 75 | 70 / 70 | 4 | 19 | 1.0000 | 0.9543 | [0.9127, 0.9862] |

The intervals above are the original **1,000-draw within-split** patient bootstraps. The selected validation scores are optimistic. Seed 11 illustrates why that distinction matters. Its selected fold reached 1.0000 on validation, then scored 0.9543 on test and missed nine Tumor observations.

## Paired study results

| Comparison | Endpoint | Mean difference [95% interval] |
| --- | --- | ---: |
| X − A | Clean AUROC | +0.0128 [+0.0026, +0.0263] |
| X − A5 | Clean AUROC | +0.0035 [-0.0012, +0.0093] |
| X − A | Corrupted AUROC | +0.0372 [+0.0270, +0.0497] |
| X − A5 | Corrupted AUROC | +0.0230 [+0.0169, +0.0291] |
| Y − A | Clean AUROC | +0.0108 [+0.0031, +0.0221] |
| Y − A | Brier | -0.0100 [-0.0174, -0.0034] |
| Y − A5 | Brier | -0.0029 [-0.0058, -0.0001] |
| Y − A5 | AURC | -0.0008 [-0.0034, +0.0016] |

**Robustness.** The 12-condition mean AUROC was 0.9492 for A, 0.9634 for A5 and 0.9864 for X. Even after accounting for the five-fold average, X retained an advantage under simulated corruption. The clean difference against A5 was less certain. [Read the matched controls and severity breakdown](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-X-Robustness-Enhanced/docs/results/2026-12-15).

**Uncertainty.** Y reduced Brier from 0.0473 to 0.0372 relative to A. Against A5, the AURC interval crosses zero. At an 80% target, Y accepted 538 observations with four errors. A accepted 560 with ten errors. The two thresholds produced different workloads. [Read the calibration and risk analysis](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-Y-Uncertainty-Aware/docs/results/2026-12-15).

The same 699 decisions yielded **15 false positives and 29 false negatives** for A, **10 and 22** for X, and **11 and 21** for Y. Seed 11 accounts for 14 errors in Y alone. The gains were uneven across the five splits.

## Why these models were retained

The December 15 workflows replaced the earlier candidates on the basis of paired internal comparisons. X raised corrupted AUROC from 0.9504 to 0.9864, a difference of +0.0360 [0.0262, 0.0488]. Y reduced Brier from 0.0535 to 0.0372 and AURC from 0.0140 to 0.0073. The Brier difference was −0.0163 [−0.0240, −0.0096]. These are comparisons of complete systems, including changed inference budgets. The published model set is A, X and Y.

## Evaluation design

The source cohort contains 694 slides (347 per class), 373 patients and 35,366 retained 512 × 512 patches at 5×. The shared encoder is frozen KimiaNet. Five outer seeds each define a development set and a held-out test set. Within each development set five patient-grouped folds determine training and validation. All 60 partition files matched across the three branches. Within each split, the audit checked patient separation and complete validation coverage.

The five test sets yield **699 slide observations** (350 Tumor and 349 Normal) from **466 unique slides and 250 unique patients**. Some patients contribute both tissue classes. Each test slide is scored once per split. Averaging the five split metrics weights splits equally. SD is the sample standard deviation across splits. Counts sum repeated observations and cannot be interpreted as unique patients.

The paired analysis uses 10,000 shared patient bootstrap draws with random seed 54421. Each patient receives the same multiplicity across slides, splits, arms and conditions in a draw. Recompute the metric within each split, average, then take the 2.5th and 97.5th percentiles. Corruption summaries weight each of the 12 shifts equally. These intervals condition on the trained models and observed data. They exclude retraining variability and carry no multiplicity correction.

Entropy ranks predictions from least to most uncertain. AURC accumulates the error fraction at each distinct entropy, weighted by the change in coverage. ECE uses ten equal-width probability bins, weighted by count. NLL uses natural logs with probabilities clipped to [10⁻⁷, 1 − 10⁻⁷]. Error AUROC ranks classification errors by entropy.

## Run identity

| Stage | Server experiment directory | Source |
| --- | ---: | ---: |
| A | `2026-12-13-axy/model-a` | [8ace2d4](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/8ace2d44b382734219f89e4c31479834d5667a67) |
| X | `2026-12-15-xy/model-x` | [44c3011](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/44c30119437bfffd7d6f1e18a5a54cc23c2a1f42) |
| Y training | `2026-12-13-axy/model-y` | [567a5d0](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/567a5d09d4ee635dfdeb55914c424a1bcae37654) |
| Y | `2026-12-15-xy/model-y` | [390edd0](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/390edd094a30e0e0ad0fef799ebd569ff3a897fa) |

The baseline architecture and configuration are from [02edc09](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/02edc09d936dfc9e298bb1980ed7a07a2820c8ad). The paired trainer used the X checkout at [8ace2d4](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/8ace2d44b382734219f89e4c31479834d5667a67) with the identical original-only configuration and a CUDA override. The A branch reproduces the baseline method. Exact artifact replay requires the recorded trainer and runtime.

The recorded training environment used Python 3.12.14 on Windows with a GeForce RTX 4070 Ti SUPER, PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130 and h5py 3.16.0. The training manifest records a provenance-verified feature cache. The run did not revalidate the raw slides. Source snapshots were compared byte-for-byte to the tracked files in the listed commits. The audit matched the frozen splits and recalculated the metrics from archived predictions. No new full-cohort training was performed for this report.

The X workflow ran on December 15 with 75 fits across three arms. The Y workflow reused 25 dropout heads from December 13. The full X and Y output manifests matched 284 and 742 files respectively. Each branch report links its own checkpoint inventory and epoch histories. A fresh standalone A run and a paired baseline have different code fingerprints.

## Evidence and reproduction

[Model commands](../../../docs/research/amil-noaug-baseline.md) · [Provenance and hashes](provenance.json) · [Published file checksums](SHA256SUMS)

- [Summary](summary.csv), [per-split results](clean.csv) and [paired intervals](intervals.csv) contain unrounded study metrics. In the interval table, `risk` and `coverage` use the 80% validation target.
- [Outer splits](splits.csv), [inner folds](folds.csv), [checkpoint selections](checkpoints.csv), [epoch histories](epochs.csv) and [stage times](timeline.csv) connect training to evaluation. The timeline covers the December 13 stages. Later ensemble wall times appear in the run details.
- [Selected-fold validation](validation.csv) and [original test summary](run-metrics.csv) include the chosen folds and original bootstrap limits.
- [Stress tests](stress.csv) include absolute probability shift, flip fraction, new errors and attention changes. [Referral](policies.csv) and [reliability](reliability.csv) give threshold behavior and non-empty calibration bins. See the linked branch reports for the controls.

The public tables use the current names A, X and Y. The provenance file records original output keys and hashes for exact archive matching. It distinguishes training from downstream scoring. Hashes of private artifacts describe the original bytes. To check the published aggregates, run `sha256sum -c SHA256SUMS` here. Recomputing patient intervals requires the authorized prediction files. The archive index digest identifies the exported checksums list.

The test sets had been examined before the follow-up. This study supports internal comparisons only. External sites, prospective referral outcomes and lesion localization were not validated.
