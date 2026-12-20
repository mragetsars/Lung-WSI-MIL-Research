# Model X — What reduced performance loss?

[Overview](../../../README.md) · [Study protocol](../protocol.md) · [Primary results](../../results/README.md) · [Reproduction](reproduce.md)

**Main finding.** Across 12 synthetic conditions, the mean AUROC advantage of X over A was **0.0372**. A clean advantage of **0.0128** accounts for part of that gap. The remaining **0.0244** is the reduction in performance loss under perturbation. Training on perturbed views produced the largest improvement in the sequence of matched controls. JPEG compression had a disproportionate influence on the average.

These are exploratory analyses of the same 699 test observations from 466 slides and 250 patients. We inspected the original results before designing the follow-up. The two additional stress tests are reported separately. Neither the primary benchmark nor the primary checkpoint selection rule changed.

## 1. How much does JPEG matter?

We first held the trained models fixed and changed which conditions enter the evaluation mean.

| Test settings | A AUROC | X AUROC | X − A [95% CI] | Reduction in loss [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| All 12 | 0.9492 | 0.9864 | +0.0372 [0.0270, 0.0497] | +0.0244 [0.0165, 0.0319] |
| Nine excluding JPEG | 0.9678 | 0.9882 | +0.0204 [0.0107, 0.0329] | +0.0076 [0.0020, 0.0130] |
| Three JPEG levels | 0.8935 | 0.9812 | +0.0877 [0.0657, 0.1106] | +0.0749 [0.0523, 0.0970] |

JPEG represents one quarter of the conditions and accounts for 76.8% of the total reduction summed across conditions. Removing it and reweighting the remaining nine equally decreases the mean reduction by 69.0%. The smaller advantage persists for the nine-condition average. The separate intervals for noise and defocus each include zero.

## 2. Which training changes helped?

These controls come from the same sealed experiment as the final X results. Each row changes one part of the preceding recipe. Except for A, each row averages five fold probabilities on a single input view at evaluation. The column on the right adjusts for each pair's clean AUROC difference.

| Training and inference | Clean | Perturbed | Loss | Reduction vs previous row [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| A, validation-selected fold | 0.9783 | 0.9492 | 0.0291 | — |
| Average all five A folds | 0.9876 | 0.9634 | 0.0242 | +0.0049 [0.0002, 0.0096] |
| Fit clean inputs with X training settings | 0.9888 | 0.9636 | 0.0253 | −0.0010 [−0.0048, 0.0024] |
| Add stain, defocus and JPEG views | 0.9886 | 0.9815 | 0.0071 | +0.0181 [0.0129, 0.0233] |
| X, add consistency weight 2 | 0.9911 | 0.9864 | 0.0047 | +0.0024 [−0.0003, 0.0049] |

![Paired reduction in AUROC loss. The interval for adding perturbed views is above zero. The intervals for the training settings and consistency steps include zero.](effects.svg)

**Matched inference.** With five heads on both sides, X reduced loss by 0.0195 [0.0134, 0.0254] relative to the A fold mean. With a single validation-selected head for each method, the reduction was 0.0236 [0.0163, 0.0307]. Single-head X achieved 0.9885 clean and 0.9830 stressed AUROC. Thus fold averaging alone cannot explain the difference.

**Consistency.** Adding the Jensen–Shannon penalty increased stressed AUROC by 0.0049 [0.0024, 0.0077]. Its additional benefit after accounting for clean AUROC remains uncertain. The step sizes depend on the comparison order. The clean training control changes multiple settings together, including learning rate, batch size and the training implementation. This design cannot isolate each setting or all interactions.

## 3. What transfers when a family is absent from training?

We retrained three times per fold, omitting JPEG, stain or defocus in turn. Each ablation uses the clean bag and two perturbed bags. Clean binary cross-entropy retains half the weight and each remaining perturbed bag receives a quarter. The consistency weight remains 2. Each row averages three severity levels of the omitted family. The final column compares the full X recipe with the corresponding omission, adjusting for clean performance.

| Test family | A AUROC | Trained without family | Full X | Reduction from including family [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| JPEG | 0.8935 | 0.9121 | 0.9812 | +0.0658 [0.0456, 0.0857] |
| Stain | 0.9650 | 0.9850 | 0.9897 | +0.0036 [−0.0001, 0.0084] |
| Local defocus | 0.9696 | 0.9898 | 0.9892 | −0.0004 [−0.0021, 0.0012] |

Training with JPEG exposure contributed substantially to the JPEG result. With JPEG omitted from fitting, the reduction versus A under JPEG was only 0.0091 [−0.0062, 0.0241]. The corresponding reductions for stain and defocus were 0.0083 [−0.0009, 0.0173] and 0.0072 [−0.00005, 0.0151]. Each interval includes zero. Omitting a family also changes the number and relative weight of views. RGB noise was absent from all training recipes.

## 4. Two additional pixel stress tests

We independently transformed the original RGB values of all 23,918 retained patches from the 466 distinct test slides. We verified patch hashes and coordinates, re-encoded with frozen KimiaNet and evaluated the original A and X checkpoints for each split. No thresholds or model parameters were refitted.

| Transformation | A AUROC | X AUROC | Reduction in loss [95% CI] | A / X sensitivity | A / X specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gamma 1.5 | 0.9569 | 0.9828 | +0.0131 [0.0013, 0.0244] | 86.8% / 90.8% | 92.3% / 95.4% |
| Horizontal blur, 9 pixels | 0.5647 | 0.9194 | +0.3418 [0.2883, 0.3934] | 100% / 92.9% | 0.6% / 61.6% |

Gamma darkening maps each channel value `v` to `round(255 × (v / 255)^1.5)`. Blur applies a uniform nine-pixel horizontal box filter to every patch. The training recipe included local defocus, so the horizontal filter tests a different blur operator. Its severity is synthetic and has no established scanner equivalent.

**Failure analysis.** At threshold 0.5 both methods initially classified 646 observations correctly. The following counts track only those observations, including repeated slides across splits.

| Condition | Both correct | Only X correct | Only A correct | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| JPEG quality 30 | 345 | 262 | 0 | 39 |
| Gaussian noise SD 9 | 537 | 31 | 27 | 51 |
| Gamma 1.5 | 601 | 29 | 12 | 4 |
| Horizontal blur | 301 | 210 | 17 | 118 |

Under horizontal blur all 210 cases preserved only by X were normal. Of 316 initially correct tumor observations, X missed 16 that A retained. Both methods misclassified 118 initially correct normal observations. The high AUROC of X therefore coexists with substantial error at the original threshold. The [illustrative slides](../../examples/README.md) show selected successes. The [error table](errors.csv) includes both directions by class and split.

## 5. Estimation and limits

For each method, loss equals clean AUROC minus mean stressed AUROC. A positive reduction means the left method lost less than the right. Equivalently, subtract the clean gap from the stressed gap. We average slide-level AUROCs equally over five splits and then over conditions. We do not pool predictions across splits. The intervals use 10,000 paired patient bootstrap draws with seed 54421. Each patient's multiplicity is shared across all their slides, splits, conditions and methods. The intervals use percentile endpoints, condition on the trained checkpoints and have no multiplicity correction.

All data come from one TCGA-LUSC cohort. The design reuses outer test splits, contains one realization per original perturbation and examines only one intensity for each new transformation. It does not establish performance in clinical use. A stronger next test would lock the models and endpoints before obtaining an independent cohort with patient identifiers for grouping, compatible slide labels and scanner or site metadata. Repeated perturbation draws, independent training seeds and paired real rescans would help distinguish acquisition effects from synthetic sensitivity.

[Split metrics](splits.csv) · [Means](means.csv) · [Paired contrasts](contrasts.csv) · [Training fits](fits.csv) · [Epoch histories](epochs.csv) · [Provenance](provenance.json)
