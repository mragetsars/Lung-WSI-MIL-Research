# Model Y — Two held-out slides

[Model overview](../../README.md#example-predictions) · [Final report](../results/README.md) · [Example measurements](samples.json)

## Selection

We selected two seed 2 test slides from different patients after inspecting the predictions. A misclassified both. The first shows a correct prediction that Y accepts. The second shows a high-confidence error by A on a slide that Y refers for review. Use the [full evaluation](../results/test.csv) to assess performance.

## Reading the images

The maps average attention over all 150 dropout draws from Y. The black and white outline marks the highest-weight tile. The last column shows its original 512 × 512 pixels at 5×. Colors run from purple at zero to yellow at the slide’s highest weight. Areas without a retained patch are transparent in the attention map. Weights sum to one per slide. These maps do not establish lesion boundaries.

| Whole slide | Patch attention | Top patch |
| :---: | :---: | :---: |
| ![Tumor slide](tumor-slide.png) | ![Tumor slide attention](tumor-map.png) | ![Highest-weight tumor slide patch](tumor-patch.png) |
| ![Normal slide](normal-slide.png) | ![Normal slide attention](normal-map.png) | ![Highest-weight normal slide patch](normal-patch.png) |

## Prediction details

A assigns a class at 50% tumor probability. Y first averages 30 dropout predictions from each of five heads and calibrates the overall mean. Y applies the same 50% class threshold, then decides separately whether to request review.

| Reference | Model A | Model Y | Entropy of Y | Y decision |
| --- | --- | --- | ---: | --- |
| Tumor | 33.51% · Normal | 92.92% · Tumor | 0.255629 | **Accept** |
| Normal | 99.53% · Tumor | 44.19% · Normal | 0.686389 | **Refer** |

The [seed 2 validation rule](../results/calibration.csv) targets 80% coverage. It accepts a prediction when the entropy of its calibrated probability is at most **0.299244 nats**. On the tumor slide Y accepts a correct prediction where A missed the tumor. On the normal slide Y withholds a correct but uncertain label for review.

![Dropout draws and means for both slides, with the A and calibrated Y probabilities](paired.svg)

Each tick is one uncalibrated draw. Overlapping ticks indicate similar values. Each circle in the first five rows marks the mean of 30 draws. The last two rows show final whole-slide probabilities. The [measurements](samples.json) include all 150 draws per slide, grouped by fold.

| Reference | Draws ≥ 50% | Raw mean | Raw variance | Calibrated P(Tumor) |
| --- | ---: | ---: | ---: | ---: |
| Tumor | 148 of 150 | 91.11% | 0.01664 | 92.92% |
| Normal | 77 of 150 | 47.71% | 0.18207 | 44.19% |

On the normal slide, 77 draws narrowly favor Tumor by count. The actual probabilities average to 47.71%, which falls to 44.19% after calibration. The model uses the mean probability for calibration. Counting votes would change the label.

A has no built-in referral step. For comparison, we fitted an entropy cutoff of **0.397272 nats** on its seed 2 validation scores. That rule would refer the tumor slide (0.637701) and accept the incorrect prediction on the normal slide (0.030092).

### How often did the models disagree?

Before referral, both models were correct on 652 of 699 observations. Y alone was correct on 15, A alone on 3 and both were wrong on 29. A slide can appear in multiple test splits.

| Review comparison | A errors / accepted | Y errors / accepted |
| --- | ---: | ---: |
| Cutoffs fitted for 80% validation coverage | 10 / 560 | 4 / 538 |
| Lowest-entropy 80% of each test split | 10 / 559 | 4 / 559 |

With [validation cutoffs](../results/policies.csv), Y referred six of the ten errors accepted by A’s comparison rule. Y also accepted the other four and made the same mistakes. Referrals require review and provide no evidence about the outcome of that review.

The [equal-count comparison](../results/risk-coverage.csv) ranks each model’s test observations by entropy within each split and retains the nearest whole number to 80%. The models can keep different slides. These pooled counts describe a retrospective ranking. The main report averages rates across splits. See the [paired counts](paired.csv) for each split.

## Source and geometry

| GDC slide | Seed | Level-zero size (px) | Patch side (px) | Patches | Peak index | Top-left (x, y) | Peak weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Tumor](https://portal.gdc.cancer.gov/files/ff64d80c-699f-4aea-97c9-943ea916e8b1) | 2 | 32,001 × 20,161 | 2,048 | 87 | 59 | (18,432, 12,288) | 13.09% |
| [Normal](https://portal.gdc.cancer.gov/files/6a5fab69-2d99-46b6-81d6-be60d60d6802) | 2 | 51,792 × 47,098 | 4,096 | 93 | 51 | (20,480, 32,768) | 12.13% |

Indices start at zero. Dimensions and patch coordinates come from the preprocessing records in level-zero pixels. The plots clip edge cells to the slide boundary. Both highlighted patches lie fully inside the slide. [samples.json](samples.json) stores each patch as `[x, y, attention]` in bag order, along with slide dimensions, decision values and image checksums.

Both images are released open-access TCGA-LUSC slides. Their file digests match the [inventory](../../metadata/dataset_inventory.csv) and GDC records. The [run metadata](../results/provenance.json) identifies the prediction export and sealed artifacts used for these examples. The images and results draw on data generated by the [TCGA Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga). We thank the tissue donors and contributing investigators.

## Reproduction

The [plot script](../../scripts/build_wsi_examples.py) requires the matching preprocessing thumbnails and original patch HDF5 files. It verifies thumbnail hashes, patch order and peak tile pixels before export. The comparison plot uses the recorded probabilities in `samples.json`. Run this command from the repository root in the development environment.

```bash
python scripts/build_wsi_examples.py --patch-root /data/patches --output /runs/model-y-examples
```

Check the published panels and measurements without any external slide files.

```bash
(cd docs/examples && sha256sum -c SHA256SUMS)
python -m pytest -q tests/test_wsi_examples.py
```
