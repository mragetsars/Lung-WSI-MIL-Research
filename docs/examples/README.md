# Model X — Two held-out slides

[Model overview](../../README.md#example-predictions) · [Final report](../results/README.md) · [Example measurements](samples.json)

## Selection

We selected two slides from different patients after inspecting the test results. Both models classified the original slides correctly. We chose a tumor slide where changing the stain caused A to miss the tumor and a normal slide where local blur caused a false alarm. X kept both labels correct. Use the [full evaluation](../results/test.csv) to assess performance.

## Reading the images

The maps average the five X heads on the original inputs. The black and white outline marks the highest-weight tile. The last column shows its original 512 × 512 pixels at 5×. Colors run from purple at zero to yellow at the slide’s highest weight. Areas without a retained patch are transparent in the attention map. Weights sum to one per slide. These maps do not establish lesion boundaries.

| Whole slide | Patch attention | Top patch |
| :---: | :---: | :---: |
| ![Tumor slide](tumor-slide.png) | ![Tumor slide attention](tumor-map.png) | ![Highest-weight tumor slide patch](tumor-patch.png) |
| ![Normal slide](normal-slide.png) | ![Normal slide attention](normal-map.png) | ![Highest-weight normal slide patch](normal-patch.png) |

## Prediction details

Both models received the same patch locations and the same perturbed pixels. Model A used its validation-selected head. Model X averaged five heads. Scores are whole-slide P(Tumor). A score of 50% or higher gives the Tumor label.

| Reference | Original patch | Same patch after change | Model A | Model X |
| --- | :---: | :---: | --- | --- |
| Tumor | ![Original tumor patch](tumor-patch.png) | ![Tumor patch after stain change](tumor-stain-3.png) | 94.81% → **10.58%**<br>False negative | 99.19% → **94.71%**<br>True positive |
| Normal | ![Original normal patch](normal-patch.png) | ![Locally blurred normal patch](normal-defocus-3.png) | 5.15% → **89.77%**<br>False positive | 4.93% → **7.07%**<br>True negative |

On the tumor slide, the stain transform increased the hematoxylin gain by 34% and decreased the eosin gain by 34% across all 24 patches. On the normal slide, a Gaussian blur with a 2.5-pixel radius affected 21 of 60 patches around a reproducibly chosen location. The outlined patch is inside that region.

The same normal patch illustrates two different kinds of shift. Training included JPEG quality 55. Quality 30 tests stronger compression. Gaussian noise was absent from training. Each transformation starts from the original pixels.

| Original | JPEG quality 30 | Gaussian noise, SD 9 |
| :---: | :---: | :---: |
| ![Original normal tissue](normal-patch.png) | ![Compressed normal tissue](normal-jpeg-3.png) | ![Normal tissue with added noise](normal-noise-3.png) |
| A 5.15% · X 4.93% | A 99.50% · X 11.60% | A 80.38% · X 17.97% |

![Paired whole-slide predictions at the highest severity for each family](paired.svg)

The [measurements](samples.json) contain all 12 settings for both slides. We verified the original and four highest-severity scores for each slide by running the saved heads on the matching frozen features. The largest absolute probability difference from the recorded predictions was below 0.000001.

### How often did the models stay correct?

Across five splits, A and X were both correct on **646 of 699** original observations. Each row follows those same 646 observations through one perturbation. Counts include repeated slides across splits.

| Highest severity | Both correct | Only X correct | Only A correct | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| H&E shift, 34% | 563 | 68 | 7 | 8 |
| Local blur, 2.5 px | 609 | 32 | 4 | 1 |
| JPEG quality 30 | 345 | 262 | 0 | 39 |
| Gaussian noise, SD 9 | 537 | 31 | 27 | 51 |

The largest difference occurred with JPEG compression. Noise produced a much smaller difference and both models failed on 51 observations. The [paired counts](paired.csv) break down all 12 settings by split. The [full robustness results](../results/stress.csv) also include observations that one or both models originally missed.

## Source and geometry

| GDC slide | Seed | Level-zero size (px) | Patch side (px) | Patches | Peak index | Top-left (x, y) | Peak weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Tumor](https://portal.gdc.cancer.gov/files/32f59558-a553-4b77-8dda-350a5ee4e18b) | 5 | 7,967 × 15,212 | 2,048 | 24 | 14 | (4,096, 6,144) | 32.29% |
| [Normal](https://portal.gdc.cancer.gov/files/75bac3cb-2cd7-4204-bc12-bab0c1ad5bfa) | 11 | 52,028 × 19,160 | 2,048 | 60 | 38 | (38,912, 8,192) | 7.32% |

Indices start at zero. Dimensions and patch coordinates come from the preprocessing records in level-zero pixels. The plots clip edge cells to the slide boundary. Both highlighted patches lie fully inside the slide. [samples.json](samples.json) stores each patch as `[x, y, attention]` in bag order, along with slide dimensions, decision values and image checksums.

Both images are released open-access TCGA-LUSC slides. Their file digests match the [inventory](../../metadata/dataset_inventory.csv) and GDC records. The [run metadata](../results/provenance.json) identifies the prediction export and sealed artifacts used for these examples. The images and results draw on data generated by the [TCGA Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga). We thank the tissue donors and contributing investigators.

## Reproduction

The [plot script](../../scripts/build_wsi_examples.py) requires the matching preprocessing thumbnails and original patch HDF5 files. It verifies thumbnail hashes, patch order and peak tile pixels before export. The altered patches use the same [perturbation code](../../src/lung_wsi_mil/robustness/conditions.py) and slide identifier as the evaluation. The comparison plot uses the recorded probabilities in `samples.json`. Run this command from the repository root in the development environment.

```bash
python scripts/build_wsi_examples.py --patch-root /data/patches --output /runs/model-x-examples
```

Check the published panels and measurements without any external slide files.

```bash
(cd docs/examples && sha256sum -c SHA256SUMS)
python -m pytest -q tests/test_wsi_examples.py
```
