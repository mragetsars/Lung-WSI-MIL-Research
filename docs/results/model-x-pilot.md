# Model X · Development-only image and encoder pilot

The verified official KimiaNet checkpoint responded to all four simulated
corruption families on real TCGA-LUSC development patches. Median relative
embedding displacement increased with severity in each family. At level 3,
defocus had the largest median among the evaluated affected patches (1.134),
followed by JPEG (0.991), noise (0.562) and H&E gain (0.526). The defocus
estimate conditions on the targeted region, so it measures the effect of
defocus where it was applied. It cannot rank how much each family harms
slide-level predictions.

## Pilot setup

The checked-in pilot selection contains 14 slides. Four pilot slides from
four patients were eligible after excluding anyone listed in **any** of the
five outer test partitions. Three slides were Normal and one was Tumor.
The audit sampled eight existing Original patches uniformly without
replacement per slide using a deterministic slide-specific stream. All
conditions used the same sampled positions. Defocus region selection used
the full patch coordinates for each slide before intersecting with the sample,
resulting in 12 targeted pilot patches across the four slides. We used the
genuine checkpoint SHA256
`f4972513e308d3197fb940177ca607bb9bb8f82690eadaec1e76190ef8b68375`.
The run used WSL CPU, Python 3.12.3, PyTorch 2.14.0+cpu, torchvision 0.29.0+cpu,
Pillow 12.3.0, NumPy 2.3.5 and scikit-image 0.26.0.

The displacement is the L2 norm of the paired change divided by the L2
norm of the clean KimiaNet embedding. Pixel change is mean absolute RGB
difference on a 0–255 scale. Medians use targeted patches and are descriptive.
Patches are clustered within four slides.

| Family | Targeted sample | Pixel MAE at levels 1 / 2 / 3 | Relative embedding displacement at levels 1 / 2 / 3 |
|---|---:|---:|---:|
| H&E gain | 32 | 2.160 / 4.071 / 6.005 | 0.208 / 0.358 / 0.526 |
| Local defocus | 12 | 6.529 / 12.844 / 17.412 | 0.619 / 0.915 / 1.134 |
| JPEG | 32 | 5.050 / 6.602 / 8.064 | 0.443 / 0.736 / 0.991 |
| RGB noise | 32 | 1.579 / 3.979 / 7.067 | 0.075 / 0.254 / 0.562 |

JPEG at level 3 caused nearly the median displacement of the clean embedding's
norm while changing RGB values by about eight levels on average. Its patch
examples show color/detail loss from subsampling and compression. The strong
defocus displacement motivates measuring whether a corrupted region carried
substantial clean attention and whether weighting moves to other patches. The
plot alone cannot tell whether tumor morphology is preserved or how far Model
A's slide score moves. No pathologist severity adjudication or slide-level
A/X comparison was performed in this pilot.

## Pipeline verification with real inputs

A separate one-slide production-path check extracted the original three-view
cache from 28 saved 512-pixel patches on an eligible development slide. The
official weights generated 28 stain perturbation embeddings and ten defocus
perturbation embeddings. The verified defocus cache reused the original
embedding bytes for the remaining 18 coordinates. Feature provenance, source
file SHA256, coordinate alignment and finite float32 values validated. Elapsed
CPU wall time was about 160 seconds for both sidecars and the clean cache
combined while other checks were running. This timing is an execution record.

To reproduce the patch audit, use the same pilot root and a new output directory.

```bash
python -m lung_wsi_mil.robustness.pilot \
  --patch-root /external/pilot14-final \
  --selection metadata/pilot14_selection.csv --splits splits \
  --weights /external/weights/KimiaNetPyTorchWeights.pth \
  --output /external/outputs/model-x-development-audit
```

The output includes per-patch diagnostics, source/checkpoint/split checksums,
the aggregate CSV, the SVG/PNG displacement plot and a patch montage. The
table above contains aggregate patch measurements. See the [complete A/X protocol](../research/model-x.md)
for model performance and trade-off analyses.
