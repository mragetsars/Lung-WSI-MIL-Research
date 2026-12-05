# README figures

The figures use the [Geist design system](https://vercel.com/geist/introduction)
for typography, neutral borders, semantic color and light and dark appearance.
The lettering uses outlines from [Geist Sans and Geist Mono](https://github.com/vercel/geist-font)
under the SIL Open Font License. Each SVG includes a text description.

- `project-status.svg` shows the project stack and research status.
- `pipeline-overview.svg` describes the inherited three-view AMIL workflow.
- `heldout-auroc.svg` reads the 25 results and five primary selections from the [supplementary report](../docs/results/all-fold-tests-2026-11-04.md).
- `patch-attention.svg` pairs vector axes and annotations with lossless crops of the three archived panels. The source figure is recorded in the history at `eea648b2`, and original slide and overlay pixels retain their archived presentation.

To rebuild the figures from the repository root, use the development environment
and a checkout of Geist Font `v1.8.2`.

```bash
git clone --depth 1 --branch v1.8.2 https://github.com/vercel/geist-font.git ../geist-font
python scripts/build_readme_figures.py --geist-source ../geist-font
```
