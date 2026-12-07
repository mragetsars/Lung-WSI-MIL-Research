# Model Y: uncertainty-aware AMIL research protocol

This is a research software extension, not a clinically validated diagnostic device.
All final metrics use one Original view per slide, with patient-grouped splits.
Use matched preprocessing, features, training-view policy, split seeds and
classification threshold when comparing separately trained baseline and Model Y.
The frozen selected checkpoint is also evaluated deterministically and with MC
Dropout, isolating the inference-mode contrast from the retraining contrast.

## Outputs and interpretation

- `predictions.csv`: slide-level mean tumor probability, population variance,
  predictive entropy (natural logarithm), classification, and inference time.
- `mc_passes_validation.csv`, `mc_passes_test.csv`: every slide-level sampled
  probability, pass index and cumulative synchronized pass time. Raw patch
  probability tensors are not persisted for every pass; per-patch means and
  population variances are exported instead, with original coordinates.
- `mc_sensitivity_*.json/csv`: nested prefixes at 5, 10, 20 and configured T
  when available. They are descriptive and correlated, not independent runs.
  The full T was fixed before test; do not select T using held-out results.
  Prefix timings omit final stacking/reduction. The main runtime includes the
  model forward and MC patch diagnostics, not feature extraction or rendering.
- `uncertainty_policy.json`: per-seed thresholds from selected-fold validation
  at 80% target coverage, with tied scores accepted together. The same threshold
  may produce different coverage on held-out slides. No test tuning.
- `patch_filter_policy.json`: exploratory pooled validation-patch variance cutoff
  targeting 80% retained patches, with the validation export checksums. Large
  bags contribute more patches. Retain all patches at or below the cutoff;
  empty bags are referred, with no manufactured probability.
- `patch_filter_report.json`: deterministic re-inference of the filtered bag,
  a reproducible single random subset of the same size, and the unfiltered
  deterministic checkpoint on identical nonempty slides. Also report full-cohort
  unfiltered performance, slide coverage, and patch retention separately.
  This is an exploratory ablation, not evidence that the removed patches were
  artifacts; the random control is one seeded draw, not a random-subset ensemble.
- `patient_bootstrap.json`: patient-cluster percentile 95% CIs, preserving all
  slides from resampled patients. CIs are conditional on model/checkpoint/policy;
  undefined resamples are counted separately for each metric. No refitting or
  pooled independent-cohort inference across repeated seeds. Small patient
  counts/low valid-resample counts limit interpretation.
- `uncertainty_distribution.*`: correct vs incorrect slide prediction groups.
- `inference_comparison.json`: same-checkpoint deterministic vs MC metrics and
  runtime; deterministic entropy policy fitted before any test pass.
- `test/research_comparison.csv`: flat seed/mode performance table, not a pooled
  independent cohort. The separately trained baseline is still required.
- `uncertainty_maps/<slide>/comparison.png/.svg`: matched source thumbnail,
  attention percentile and patch MC variance; their coverage arrays must match.
  Patch-level probabilities are weakly supervised scores from the shared slide
  classifier, not calibrated tumor-localization labels. Unsampled regions are
  unknown. High uncertainty is a candidate for review, not confirmed artifact.

## Gates before scientific claims

1. Run all software tests and verify the actual 14-WSI/42-bag pilot with official
   feature/geometry provenance. CPU tests alone do not validate CUDA/MPS.
2. Lock model variants, dropout rate, T and thresholds/hyperparameter selection
   protocol using training/validation, never test. Use a fresh experiment output
   directory because source/config hashes prevent reuse of stale runs.
3. Run paired baseline/Model Y on identical split seeds and preprocessing;
   if augmentation differs, treat it as a separate factor, not a pure MC effect.
4. Review matched attention/variance maps and patch-filter ablation on real WSIs.
   Report coverage, risk, performance, calibration, runtime and limitations,
   including single-class or empty groups. No guaranteed AUROC improvement.
5. Integrate with Model Z only after comparison and acceptance; do not describe
   the synthetic smoke tests as scientific findings or clinical validation.
