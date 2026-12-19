# Model X — Robustness to image degradation

[A and paired comparison](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline/docs/results/2026-12-15) · [X robustness](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-X-Robustness-Enhanced/docs/results/2026-12-15) · [Y uncertainty](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-Y-Uncertainty-Aware/docs/results/2026-12-15)

**TCGA-LUSC · 13–15 December 2026 · Internal repeated-split evaluation**

Across 12 simulated corruptions, **mean AUROC was 0.9864** for X and 0.9492 for A. At JPEG quality 30, X correctly classified 85.1% of Normal slides on average, compared with 9.8% for A.

![AUROC by perturbation severity, with the largest separation at JPEG quality 30](figure.png)

## Clean-slide results

| Method | AUROC ± SD | AP | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.9783 ± 0.0136 | 0.9745 | 0.9369 | 0.9170 | 0.9569 | 0.0473 | 0.0172 |
| A5 control | 0.9876 ± 0.0125 | 0.9890 | 0.9513 | 0.9427 | 0.9598 | 0.0401 | 0.0081 |
| Clean control | 0.9888 ± 0.0121 | 0.9909 | 0.9556 | 0.9428 | 0.9684 | 0.0365 | 0.0080 |
| Views control | 0.9886 ± 0.0106 | 0.9904 | 0.9499 | 0.9313 | 0.9685 | 0.0385 | 0.0086 |
| X | 0.9911 ± 0.0075 | 0.9917 | 0.9542 | 0.9371 | 0.9714 | 0.0354 | 0.0059 |

A is the validation-selected original-view baseline. A5 is a control averaging its five fold probabilities within each split. All methods use a 0.5 classification threshold. Higher AUROC and average precision (AP) indicate better ranking. Lower Brier and area under the risk–coverage curve (AURC) indicate smaller probability errors and lower selective risk, respectively.

### Model X by outer seed

| Seed | Slides | AUROC | AP | Accuracy | Sens. | Spec. | Brier | AURC | FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 141 | 0.9972 | 0.9972 | 0.9716 | 0.9859 | 0.9571 | 0.0224 | 0.0015 | 3 / 1 |
| 3 | 139 | 0.9919 | 0.9928 | 0.9424 | 0.9143 | 0.9710 | 0.0369 | 0.0053 | 2 / 6 |
| 5 | 138 | 0.9931 | 0.9942 | 0.9710 | 0.9565 | 0.9855 | 0.0286 | 0.0054 | 1 / 3 |
| 7 | 141 | 0.9954 | 0.9955 | 0.9574 | 0.9429 | 0.9718 | 0.0303 | 0.0030 | 2 / 4 |
| 11 | 140 | 0.9782 | 0.9788 | 0.9286 | 0.8857 | 0.9714 | 0.0588 | 0.0143 | 2 / 8 |

## Training and controls

For each of 25 seed–fold pairs, the trainer initializes three AMIL heads with matching weights and slide orders. Each head sees the same frozen KimiaNet patch coordinates. It uses masked batches of 16 slides, AdamW at 0.0006, weight decay 0.00001 and up to 100 epochs. Selection maximizes clean validation AUROC, breaking ties by lower binary cross-entropy (BCE). Training stops after ten epochs without improvement.

| Training arm | Objective | Fits | Epochs logged | Median best epoch |
| --- | --- | ---: | ---: | ---: |
| Clean control | Original BCE | 25 | 555 | 9 |
| Views control | ½ original BCE plus ⅙ per altered view | 25 | 587 | 11 |
| X | Views objective plus 2 × Jensen–Shannon divergence | 25 | 589 | 10 |

The three altered views are stain level 2, local defocus level 1 and JPEG level 2. Consistency compares four Bernoulli predictions. It places no direct constraint on patch attention. The final score averages the five fold probabilities within a split. The single-fold control uses clean validation selection. The stage took **216.5 seconds** for verification, 75 fits and evaluation with existing features. The log reached the last fit at 146.6 seconds. Extracting the 12 caches and fitting A occurred earlier.

## What changed under corruption

The table gives **mean AUROC** for each arm and the specificity and label-flip rate for X at 0.5. Each row represents the same 699 test observations. The clean input and twelve shifts give 9,087 slide–condition rows.

| Condition | A | A5 | Clean control | Views control | X | X spec. | X flips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stain-1 · ±12% | 0.9790 | 0.9867 | 0.9888 | 0.9907 | 0.9924 | 0.9656 | 0.0057 |
| stain-2 · ±23% | 0.9680 | 0.9820 | 0.9840 | 0.9890 | 0.9903 | 0.9599 | 0.0229 |
| stain-3 · ±34% | 0.9480 | 0.9696 | 0.9716 | 0.9845 | 0.9864 | 0.9399 | 0.0372 |
| defocus-1 · 0.8 px | 0.9716 | 0.9855 | 0.9840 | 0.9864 | 0.9890 | 0.9742 | 0.0085 |
| defocus-2 · 1.5 px | 0.9689 | 0.9842 | 0.9847 | 0.9885 | 0.9912 | 0.9743 | 0.0157 |
| defocus-3 · 2.5 px | 0.9683 | 0.9856 | 0.9866 | 0.9860 | 0.9875 | 0.9829 | 0.0171 |
| jpeg-1 · Q80 | 0.9704 | 0.9807 | 0.9763 | 0.9850 | 0.9865 | 0.9800 | 0.0271 |
| jpeg-2 · Q55 | 0.8950 | 0.9270 | 0.9204 | 0.9807 | 0.9851 | 0.9627 | 0.0329 |
| jpeg-3 · Q30 | 0.8151 | 0.8107 | 0.8191 | 0.9531 | 0.9719 | 0.8511 | 0.0901 |
| noise-1 · SD 2 | 0.9779 | 0.9872 | 0.9884 | 0.9881 | 0.9905 | 0.9656 | 0.0086 |
| noise-2 · SD 5 | 0.9754 | 0.9860 | 0.9860 | 0.9838 | 0.9881 | 0.9172 | 0.0414 |
| noise-3 · SD 9 | 0.9534 | 0.9757 | 0.9732 | 0.9623 | 0.9783 | 0.7397 | 0.1428 |

The largest difference was at JPEG quality 30. A retained 98.3% sensitivity but its specificity fell to 9.8%. X retained 97.4% sensitivity with 85.1% specificity. Across all corruptions, mean absolute probability movement fell from 0.1334 to 0.0526 and the share of initially correct observations that became errors, divided by all observations, fell from 11.08% to 2.69%.

| Contrast | Endpoint | Mean difference [95% interval] |
| --- | --- | ---: |
| X − A | All corruptions | +0.0372 [+0.0270, +0.0497] |
| X − A5 | All corruptions | +0.0230 [+0.0169, +0.0291] |
| X − clean control | All corruptions | +0.0228 [+0.0162, +0.0300] |
| X − views control | All corruptions | +0.0049 [+0.0024, +0.0077] |
| X − views control | Clean slides | +0.0025 [-0.0011, +0.0069] |
| X − views control | Reduction in AUROC drop | +0.0024 [-0.0003, +0.0049] |
| X − A5 | Noise only | +0.0026 [-0.0019, +0.0078] |
| X − views control | JPEG Q30 | +0.0188 [+0.0108, +0.0277] |

The views control reached 0.9815 across corruptions, accounting for most of the improvement over the 0.9636 clean control. The added penalty improved corrupted AUROC by 0.0049. Its effect on the drop relative to clean performance remains uncertain. Drop reduction subtracts the clean AUROC difference from the corrupted difference.

**Selection evidence.** The earlier candidate had mean corrupted AUROC 0.9504 and clean AUROC 0.9714. The retained system improved those endpoints by 0.0360 [0.0262, 0.0488] and 0.0197 [0.0079, 0.0350]. The optimization, training views and ensemble size changed together.

JPEG sensitivity on earlier test results informed this design. Noise is the only corruption family absent from training. The noise-only difference against A5 includes zero. Each condition uses one fixed perturbation draw, and the transformed tissue has no separate expert adjudication. Real acquisition shifts remain untested.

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

The reference was trained in the paired checkout at `8ace2d4`. The X run uses this reference fingerprint and 12 verified corruption cache hashes. The recorded workflow is unchanged. The 25 X checkpoints and the two 25-head controls were fit in the final run. All 284 entries in its completion manifest matched the server bytes.

The recorded training environment used Python 3.12.14 on Windows with a GeForce RTX 4070 Ti SUPER, PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130 and h5py 3.16.0. The training manifest records a provenance-verified feature cache. The run did not revalidate the raw slides. Source snapshots were compared byte-for-byte to the tracked files in the listed commits. The audit matched the frozen splits and recalculated the metrics from archived predictions. No new full-cohort training was performed for this report.

## Evidence and reproduction

[Model commands](../../../docs/research/model-x.md) · [Provenance and hashes](provenance.json) · [Published file checksums](SHA256SUMS)

- [Summary](summary.csv), [per-split results](clean.csv) and [paired intervals](intervals.csv) contain unrounded study metrics. In the interval table, `risk` and `coverage` use the 80% validation target.
- [Outer splits](splits.csv), [inner folds](folds.csv), [checkpoint selections](checkpoints.csv), [epoch histories](epochs.csv) and [stage times](timeline.csv) connect training to evaluation. The timeline covers the December 13 stages. Later ensemble wall times appear in the run details.
- [Condition metrics](stress.csv) include probability shifts, label flips, clean-correct to shifted-wrong fractions, attention total variation and top-ten overlap. Blank attention cells indicate unavailable diagnostics.
- [Run metrics](run-metrics.csv) retain all 520 split–condition–arm rows, including single-fold controls. The suffix `_single` denotes a diagnostic based on clean validation selection.

The public tables use the current names A, X and Y. The provenance file records original output keys and hashes for exact archive matching. It distinguishes training from downstream scoring. Hashes of private artifacts describe the original bytes. To check the published aggregates, run `sha256sum -c SHA256SUMS` here. Recomputing patient intervals requires the authorized prediction files. The archive index digest identifies the exported checksums list.

The test sets had been examined before the follow-up. This study supports internal comparisons only. External sites, prospective referral outcomes and lesion localization were not validated.
