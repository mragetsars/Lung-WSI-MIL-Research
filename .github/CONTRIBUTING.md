# Contributing

## Setup and checks

Use Python 3.12 and `python -m pip install -e ".[dev]"` after installing the
appropriate torch/torchvision pair. Run the commands in the
[verification section](../README.md#verification) and `python -m build` before
submitting changes. Ruff config and pytest discovery live in `pyproject.toml`.

## Identity and ownership

Choose the identity of the contributor whose work you are committing:

```bash
python scripts/configure_git.py mragetsars
# Or, for karmooPA's changes:
python scripts/configure_git.py karmooPA
```

This changes only repository-local settings, enables the checked-in commit
hook and selects the [commit template](../.gitmessage.txt). Author **and** committer
must use the same canonical pair for each commit.

| Name | Email |
| --- | --- |
| `mragetsars` | `mragetsars@gmail.com` |
| `karmooPA` | `kardostmohammad.h.p@gmail.com` |

Keep commits scoped to one contributor's responsibility. Cross-module callers
may move with an API migration; retain original ancestry and avoid attributing
another person's implementation to the integrator. See the
[ownership audit](../docs/development/ownership.md). A name/email setting records
attribution; it does not create a cryptographic signature or establish authorship.

## Branches and commits

`Model-Z-Integrated` is the default branch. Its starting point is the
three-view AMIL reference. Use `Model-A-Baseline` for the Original-only
comparison and the X and Y branches for the respective robustness and
uncertainty experiments. Base short-lived branches on the model they affect.
The [pipeline history](../docs/development/pipeline-history.md) records the source
repository's original branch and tag names.

Use the commit template for a specific Conventional Commit subject. In the
body, record why the change was made and what verified it when useful:

```text
feat(mil): add patient-level validation metrics
fix(workflows): reject stale source identities on resume
docs(data): explain frozen cohort selection
```

Keep commits small enough to review and include the relevant verification in the
PR description. Local hooks check identities and subjects, and CI verifies
commits made after the imported source snapshot. Perform merges locally with
one of the two allowed identities if the policy must also hold for merge
committers. Hosting-generated merge commits can introduce a service identity.

## Files and scientific changes

Reusable implementation belongs under `src/lung_wsi_mil/`; repository-only tools
and compatibility launchers belong under `scripts/`. Update callers, doc links,
entry points and provenance code inputs when moving code. Add tests for changed
behavior and keep the public HDF5/Dataset/collate/AMIL contracts explicit.

Keep raw WSIs, model weights, caches, virtual environments and full prediction
exports outside version control. The [two open-access examples](../docs/examples/README.md)
use released tissue images with source links. Keep slide labels, barcodes and
patient identifiers out of the illustrations. Preserve the frozen `metadata/source/` files
and patient partitions. Publish one final experiment in `docs/results/`. Keep
the scope of Model A to its own scores. Compare Model X or Model Y only to A
in the corresponding branch, with a matching reference export.

When replacing an experiment, verify the run fingerprints and rebuild the
tables, [report](../docs/results/README.md), [figure](../scripts/build_readme_figures.py)
and checksums together. Keep the same section order, column meanings and
metric units in all three branches. From the checkout root, run the following
after reviewing every change to the evidence.

```bash
python scripts/build_readme_figures.py
(cd docs/results && sha256sum *.csv *.svg provenance.json > SHA256SUMS)
python -m pytest -q tests/test_published_results.py
```

Describe any device or real-data checks that were skipped.
