# Paper experiment

This directory reproduces the empirical section of the course paper.

## Protocol

- Dataset: UCI Heart Failure Clinical Records (299 patients, 96 deaths).
- Features: 11 baseline variables; follow-up `time` is excluded to avoid leakage.
- Models: logistic regression, random forest, gradient boosting.
- Validation: 5-fold stratified cross-validation; within each training fold,
  20% is held out for temperature scaling; the test fold is used only for
  evaluation.
- Uncertainty: 2000 stratified bootstrap resamples for the main metrics.
- Stress tests: 10/20/30% MCAR missingness and 10/20% Gaussian noise.
- Threshold: 0.5; decision-curve thresholds 0.01–0.60.
- Seed: 42.

## Reproduce

```bash
python paper/run_experiment.py   # writes paper/results/*.json
python paper/make_figures.py     # writes paper/figures/*.png
```

`paper/results/` is git-ignored because it can be regenerated. The figures in
`paper/figures/` are committed so that the paper can be rebuilt without
rerunning the experiment.

## Expected summary

| Model | AUROC | ECE raw | ECE calibrated | Max subgroup AUROC gap | Max subgroup sensitivity gap | Max AUROC drop |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.776 | 0.057 | 0.056 | 0.060 | 0.216 | 0.047 |
| Random forest | 0.800 | 0.098 | 0.068 | 0.024 | 0.174 | 0.055 |
| Gradient boosting | 0.723 | 0.114 | 0.072 | 0.018 | 0.154 | 0.020 |

Small differences may occur across BLAS/CPU implementations; the protocol and
seeds are fixed, so the conclusions should be stable.
