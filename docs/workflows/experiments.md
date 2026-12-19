# Model X — Experiment verification

## Inputs and preflight

The [branch pipeline](pipeline.md) specifies the feature and partition checks. Use only a complete verified cache, the frozen slide inventory and patient partitions. An interrupted or mismatched stage cannot supply the final report.

## Public evidence

Run from the repository root in the development environment.

```bash
python scripts/build_readme_figures.py
(cd docs/results && sha256sum -c SHA256SUMS)
python -m pytest -q tests/test_published_results.py
```

The figure reads [test.csv](../results/test.csv) and uses a transparent SVG with an identical scale for the five seeds. The comparison plot uses the same methods as the paired report. The tests verify each checkpoint’s epoch, split counts, reported means, comparison scope, file hashes and plot. The checksum manifest covers every published data file and plot. The private file hashes in [provenance.json](../results/provenance.json) refer to the unmodified execution artifacts.

## Software checks

```bash
LUNG_WSI_HISTORY_REVISION=eea648b2bbf2a9cf5d1a270facd6f9db8252c0e9..HEAD \
  python scripts/run_quality_checks.py
python -m build
```

Use a full Git checkout for the history check. The quality runner tests formatting, imports, compilation, tests, frozen source integrity, audit replay, dependency compatibility and commit policy. Optional device and real-data checks require their own inputs.

## Replication with private files

1. Recreate the [recorded environment and source](../research/protocol.md#recorded-execution). Confirm feature, inventory, split and configuration hashes. Keep existing run directories read-only.
2. Check each best checkpoint and training history against [checkpoints.csv](../results/checkpoints.csv). Confirm that test patients were absent from training and validation for the corresponding split.
3. Join the held-out predictions by seed, slide, patient and true label. Preserve one record per condition. Apply the 0.5 threshold, compute each metric per split and take the unweighted mean. Aggregate confusion counts by summing.
4. For uncertainty intervals, resample patient identifiers globally. Use each patient’s multiplicity in every split and condition. Follow the [metric definitions](../results/README.md#reading-the-metrics) and compare the resulting estimates with [intervals.csv](../results/intervals.csv).

Patient-level checks and bootstrap replication require authorized prediction files. Public summary checks alone cannot reproduce those draws. The original images were not reverified during this analysis.
