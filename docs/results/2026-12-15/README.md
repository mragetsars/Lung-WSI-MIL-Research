# Model Y — Calibrated uncertainty and referral

[A and paired comparison](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-A-Baseline/docs/results/2026-12-15) · [X robustness](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-X-Robustness-Enhanced/docs/results/2026-12-15) · [Y uncertainty](https://github.com/mragetsars/Lung-WSI-MIL-Research/tree/Model-Y-Uncertainty-Aware/docs/results/2026-12-15)

**TCGA-LUSC · 13–15 December 2026 · Internal repeated-split evaluation**

At a validation target of 80% coverage, **Y retained 538 of 699 test observations**. Four retained predictions were wrong, including three false negatives. The remaining 161 observations contained 28 of the 32 errors.

![Risk at equal ranking budgets and observed coverage for validation-selected thresholds](figure.png)

## Clean-slide results

| Method | AUROC ± SD | AP | Accuracy | Sensitivity | Specificity | Brier ↓ | AURC ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.9783 ± 0.0136 | 0.9745 | 0.9369 | 0.9170 | 0.9569 | 0.0473 | 0.0172 |
| A5 control | 0.9876 ± 0.0125 | 0.9890 | 0.9513 | 0.9427 | 0.9598 | 0.0401 | 0.0081 |
| DET5 control | 0.9888 ± 0.0118 | 0.9902 | 0.9528 | 0.9399 | 0.9656 | 0.0382 | 0.0076 |
| MC5 control | 0.9892 ± 0.0114 | 0.9906 | 0.9528 | 0.9399 | 0.9656 | 0.0378 | 0.0070 |
| Y | 0.9892 ± 0.0114 | 0.9906 | 0.9542 | 0.9399 | 0.9684 | 0.0372 | 0.0073 |

A is the validation-selected original-view baseline. A5 is a control averaging its five fold probabilities within each split. All methods use a 0.5 classification threshold. Higher AUROC and average precision (AP) indicate better ranking. Lower Brier and area under the risk–coverage curve (AURC) indicate smaller probability errors and lower selective risk, respectively.

### Model Y by outer seed

| Seed | Slides | AUROC | AP | Accuracy | Sens. | Spec. | Brier | AURC | FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 141 | 0.9990 | 0.9990 | 0.9858 | 0.9859 | 0.9857 | 0.0167 | 0.0006 | 1 / 1 |
| 3 | 139 | 0.9928 | 0.9931 | 0.9640 | 0.9571 | 0.9710 | 0.0341 | 0.0044 | 2 / 3 |
| 5 | 138 | 0.9956 | 0.9958 | 0.9565 | 0.9420 | 0.9710 | 0.0298 | 0.0029 | 2 / 4 |
| 7 | 141 | 0.9885 | 0.9917 | 0.9645 | 0.9429 | 0.9859 | 0.0316 | 0.0088 | 1 / 4 |
| 11 | 140 | 0.9700 | 0.9731 | 0.9000 | 0.8714 | 0.9286 | 0.0739 | 0.0195 | 5 / 9 |

## Training and calibration

Y uses the 25 validation-selected original-view AMIL weights trained with dropout 0.25. Adam used learning rate 0.0001, weight decay 0.00001, batch size two, a 100-epoch cap and patience ten. The training log records **680 epochs in 1,678.7 seconds**. The calibrated ensemble stage took **20.1 seconds** using these frozen weights, including validation, test inference and export.

For each outer split, one held-out inner-fold prediction per development slide supplies the calibration set. The five validation folds partition that set. A positive-slope sigmoid maps the log odds of the mean MC probability to a calibrated probability. Its penalty is 0.005 / 2 times the squared distance of slope and bias from (1, 0). The script fits all five policies before test inference. The audit refitted the five sigmoids and checked all 45 thresholds against the saved acceptance decisions.

| Seed | OOF slides | Slope | Bias | 80% entropy cutoff |
| --- | ---: | ---: | ---: | ---: |
| 2 | 553 | 1.1608 | -0.1270 | 0.2992 |
| 3 | 555 | 1.4723 | 0.0157 | 0.2634 |
| 5 | 556 | 1.0424 | -0.2884 | 0.2368 |
| 7 | 553 | 1.1131 | -0.0102 | 0.1926 |
| 11 | 554 | 1.1841 | -0.0450 | 0.0576 |

At test time the model averages 30 dropout draws per fold across five folds, then applies the fitted sigmoid. DET5 disables dropout with those same weights. MC5 averages the stochastic predictions before calibration. The monotone map preserved within-split AUROC. It can change threshold decisions and the entropy ranking.

## Selective prediction

Predictions with entropy at or below the validation cutoff are retained. The rest are referred. Risk is the misclassification rate among retained predictions. Counts sum over test observations. Rates average the five split-specific rates.

| Target | Method | Coverage | Kept | Errors | FN kept | Referred | Errors referred | Mean risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70% | A | 70.42% | 492 | 9 | 6 | 207 | 35 | 1.83% |
| 70% | DET5 control | 63.53% | 444 | 2 | 2 | 255 | 31 | 0.49% |
| 70% | MC5 control | 63.96% | 447 | 2 | 2 | 252 | 31 | 0.49% |
| 70% | Y | 63.67% | 445 | 2 | 2 | 254 | 30 | 0.50% |
| 80% | A | 80.13% | 560 | 10 | 6 | 139 | 34 | 1.78% |
| 80% | DET5 control | 76.40% | 534 | 4 | 3 | 165 | 29 | 0.81% |
| 80% | MC5 control | 76.69% | 536 | 4 | 3 | 163 | 29 | 0.81% |
| 80% | Y | 76.97% | 538 | 4 | 3 | 161 | 28 | 0.81% |
| 90% | A | 88.84% | 621 | 15 | 10 | 78 | 29 | 2.41% |
| 90% | DET5 control | 89.99% | 629 | 12 | 9 | 70 | 21 | 1.93% |
| 90% | MC5 control | 90.56% | 633 | 12 | 9 | 66 | 21 | 1.91% |
| 90% | Y | 90.71% | 634 | 11 | 9 | 65 | 21 | 1.76% |

At the **80% target**, 4 / 538 gives 0.74% risk when pooling decisions. Averaging the five risks gives 0.81%. Coverage was 76.97% on average. Three retained errors were false negatives. The referred set contained 28 / 32 errors. A had higher coverage with ten retained errors. Under an equal 80% ranking budget, Y, MC5 and DET5 all averaged 0.71% risk, compared with 1.79% for A.

## Which changes matter?

| Contrast | Endpoint | Mean difference [95% interval] |
| --- | --- | ---: |
| Y − A | Brier | -0.0100 [-0.0174, -0.0034] |
| Y − A | AURC | -0.0099 [-0.0205, -0.0028] |
| Y − A5 | Brier | -0.0029 [-0.0058, -0.0001] |
| Y − A5 | AURC | -0.0008 [-0.0034, +0.0016] |
| Y − DET5 | Brier | -0.0010 [-0.0024, +0.0004] |
| Y − MC5 | Brier | -0.0006 [-0.0019, +0.0009] |
| Y − MC5 | AURC | +0.0002 [-0.0001, +0.0006] |

**Selection evidence.** Relative to the earlier selected-fold MC procedure, Brier fell from 0.0535 to 0.0372 (difference −0.0163 [−0.0240, −0.0096]) and AURC from 0.0140 to 0.0073 (−0.0067 [−0.0124, −0.0026]). Accuracy rose by 2.14 percentage points. At the same validation target of 80%, coverage fell by 2.01 points.

The advantage over the deterministic ensemble is uncertain. Calibration slightly improved Brier relative to MC5 and slightly increased AURC. Seed 11 had 14 errors in Y, one more than A. Inner validation also informed early stopping, and the calibration input comes from individual folds while test scores average five. Independent calibration and external testing remain open.

## Uncertainty and runtime

Across all 699 decisions, mean calibrated entropy was 0.448 nats on errors and 0.122 on correct predictions. Mean raw variance was 0.0528 and 0.0077 respectively. The raw decomposition adds mean within-fold mask variance to the variance of fold means. Disagreement is the entropy of the uncalibrated mean minus mean draw entropy.

A separate synchronized GPU benchmark gave median times of **5.33 ms** per observation for five deterministic calls and **11.64 ms** for the 30-draw protocol across five folds. The stochastic call also performs a deterministic forward and transfers maps. Disk I/O, feature extraction and export are excluded. Shorter draw counts in the metric tables are correlated prefixes of the same 30 draws.

## Evaluation design

The source cohort contains 694 slides (347 per class), 373 patients and 35,366 retained 512 × 512 patches at 5×. The shared encoder is frozen KimiaNet. Five outer seeds each define a development set and a held-out test set. Within each development set five patient-grouped folds determine training and validation. All 60 partition files matched across the three branches. Within each split, the audit checked patient separation and complete validation coverage.

The five test sets yield **699 slide observations** (350 Tumor and 349 Normal) from **466 unique slides and 250 unique patients**. Some patients contribute both tissue classes. Each test slide is scored once per split. Averaging the five split metrics weights splits equally. SD is the sample standard deviation across splits. Counts sum repeated observations and cannot be interpreted as unique patients.

The paired analysis uses 10,000 shared patient bootstrap draws with random seed 54421. Each patient receives the same multiplicity across slides, splits, arms and conditions in a draw. Recompute the metric within each split, average, then take the 2.5th and 97.5th percentiles. Corruption summaries weight each of the 12 shifts equally. These intervals condition on the trained models and observed data. They exclude retraining variability and carry no multiplicity correction.

Entropy ranks predictions from least to most uncertain. AURC accumulates the error fraction at each distinct entropy, weighted by the change in coverage. ECE uses ten equal-width probability bins, weighted by count. NLL uses natural logs with probabilities clipped to [10⁻⁷, 1 − 10⁻⁷]. Error AUROC ranks classification errors by entropy.

## Run identity

| Stage | Server experiment directory | Source |
| --- | ---: | ---: |
| A | `2026-12-13-axy/model-a` | [8ace2d4](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/8ace2d44b382734219f89e4c31479834d5667a67) |
| Y training | `2026-12-13-axy/model-y` | [567a5d0](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/567a5d09d4ee635dfdeb55914c424a1bcae37654) |
| Y | `2026-12-15-xy/model-y` | [390edd0](https://github.com/mragetsars/Lung-WSI-MIL-Research/commit/390edd094a30e0e0ad0fef799ebd569ff3a897fa) |

The ensemble used all 25 checkpoints from the training run at `567a5d0`. The training fingerprint matched the parent in the final protocol. This stage added calibration and evaluation without updating model weights. All 742 entries in its completion manifest matched the server bytes.

The recorded training environment used Python 3.12.14 on Windows with a GeForce RTX 4070 Ti SUPER, PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130 and h5py 3.16.0. The training manifest records a provenance-verified feature cache. The run did not revalidate the raw slides. Source snapshots were compared byte-for-byte to the tracked files in the listed commits. The audit matched the frozen splits and recalculated the metrics from archived predictions. No new full-cohort training was performed for this report.

For exact replay of the archived checkpoint directory, use the execution commit above. The current branch formats the training sources to the project standard. Their parsed Python syntax trees matched the recorded code, but the file hashes changed. The new command can train a fresh compatible set or reuse one produced by this checkout.

## Evidence and reproduction

[Model commands](../../../docs/development/model-y-uncertainty.md) · [Provenance and hashes](provenance.json) · [Published file checksums](SHA256SUMS)

- [Summary](summary.csv), [per-split results](clean.csv) and [paired intervals](intervals.csv) contain unrounded study metrics. In the interval table, `risk` and `coverage` use the 80% validation target.
- [Outer splits](splits.csv), [inner folds](folds.csv), [checkpoint selections](checkpoints.csv), [epoch histories](epochs.csv) and [stage times](timeline.csv) connect training to evaluation. The timeline covers the December 13 stages. Later ensemble wall times appear in the run details.
- [Fold validation](validation.csv), [fitted policies](calibration.csv), [referral counts](policies.csv) and [reliability bins](reliability.csv) separate policy fitting from test scoring.
- [Risk by retained fraction](risk-coverage.csv) ranks observations by entropy at 5-point budget increments. [Uncertainty](uncertainty.csv) separates correct decisions and errors. [GPU timings](timing-ms.csv) summarize the separate benchmark.
- [Run metrics](run-metrics.csv) contain all 25 seed–arm rows. `det_single` and `mc_single` are validation-selected single-fold controls. `mc5_t*` denotes prefix diagnostics. The parent selection flag in the checkpoint table applies only to single-fold diagnostics.

The public tables use the current names A, X and Y. The provenance file records original output keys and hashes for exact archive matching. It distinguishes training from downstream scoring. Hashes of private artifacts describe the original bytes. To check the published aggregates, run `sha256sum -c SHA256SUMS` here. Recomputing patient intervals requires the authorized prediction files. The archive index digest identifies the exported checksums list.

The test sets had been examined before the follow-up. This study supports internal comparisons only. External sites, prospective referral outcomes and lesion localization were not validated.
