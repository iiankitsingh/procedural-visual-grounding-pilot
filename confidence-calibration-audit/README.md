# Confidence calibration of a frozen synthetic visual pointer

Earlier [absent-object abstention study](../absent-object-abstention/README.md) calibrated decision thresholds for a fictional closed-vocabulary pointer, not probabilities. Here we ask whether simple empirical development-only probabilities of a correct visible-mask point are well calibrated across the same synthetic test conditions, and how they change under explicitly constructed target-presence weighting. This is a retrospective reanalysis of already published data, not fresh scene generation or an independent confirmatory experiment. No natural imagery, new model, external assets, real UI/operational targeting or real-world claims.

## Results at the original empirical mix (25% present)

Every query receives a probability, including the no-component fallback; coverage is 100%, not selective acceptance. The correct-event label is the archived predicted pixel falling on the visible fictional target mask; absence is always incorrect. We fit three fixed estimators on mixed development and separately on clean-only development: smoothed constant, pre-specified IoU bins, and pre-specified shape-margin bins. The original test decisions are never used to fit probabilities. The table reports Brier score (mean squared probability error, smaller better), fixed ten-bin ECE (weighted mean absolute calibration gap), and pooled mean probability; actual empirical hit rate is **266/1,152 = 23.09%** for every estimator because the pointer itself never changes.

| Development | Estimator | Mean probability | Brier | ECE |
|---|---|---:|---:|---:|
| Mixed | Constant | 23.01% | .1776 | .0008 |
| Mixed | IoU bins | 22.69% | .0626 | .0235 |
| Mixed | Margin bins | 22.38% | .0513 | .0180 |
| Clean only | Constant | 25.34% | .1781 | .0225 |
| Clean only | IoU bins | 19.92% | .0699 | .0317 |
| Clean only | Margin bins | 22.96% | .0548 | .0339 |

The pre-specified retrospective primary comparison, mixed-dev margin minus mixed-dev constant Brier, is **−0.12629** (descriptive paired cluster-bootstrap percentile interval **−0.13505 to −0.11630**). We resampled 72 complete 16-query layout clusters within 18 reference strata, 3,000 draws; this is not a significance test, formal coverage claim, or extrapolation to real scenes. Brier rewards probability accuracy and is sensitive to discrimination and calibration; it is not a pure calibration measure. The constant has near-zero pooled ECE here because its development mean closely matches the test marginal event rate, but it cannot distinguish different queries and has much worse Brier score. A low pooled ECE alone does not establish useful confidence.

### Calibration varies by condition

The mixed-development margin estimator illustrates the disparity:

| Condition | Mean probability | Empirical hit | Brier | ECE |
|---|---:|---:|---:|---:|
| Clean | 24.28% | 25.00% | .0036 | .0413 |
| Rotation only | 25.11% | 24.65% | .0171 | .0257 |
| Appearance shift | 23.74% | 23.96% | .0069 | .0441 |
| Joint rotation, shift, occlusion | 16.38% | 18.75% | .1775 | .1644 |

The joint condition has a modest pooled mean gap but substantially larger bin-level discrepancy and Brier. This is an empirical finding for the archived artificial conditions, not evidence of physical, human or model mechanisms. Sixteen test queries have no components (the separate bin is unobserved in mixed development and uses the dev constant); there are also 216 empty-training-bin fallbacks for clean-only IoU, indicating transfer to score regions the clean development set did not cover. Empty-bin fallback counts are reported, not silently excluded.

## Constructed presence mix sensitivity (reweighting, not new test data)

Reweight the same matched queries to a nominal 50% or 75% present mixture without refitting or changing probabilities. The following values are weighted diagnostics, not empirically sampled new populations or prevalence-adjusted probability guarantees. For the mixed-development margin estimator:

| Constructed presence mix | Weighted mean probability | Weighted hit | Weighted Brier | Weighted ECE |
|---|---:|---:|---:|---:|
| 25% (original empirical mix) | 22.38% | 23.09% | .0513 | .0180 |
| 50% | 39.19% | 46.18% | .0765 | .0728 |
| 75% | 56.01% | 69.27% | .1017 | .1338 |

At 75% constructed presence, the original dev-fit probabilities underpredict this weighted hit rate by 13.26 percentage points. Changing the mix changes the probability-estimation target; it is deliberately not a claim about any natural target prevalence. The fixed estimator probabilities are unchanged; only their weights differ. Original present/absent variants and appearance conditions share layouts. Weighted metrics, subgroup estimates and ECE are descriptive and depend jointly on the specified task and probability-bin scheme; they do not have ordinary row-iid uncertainty intervals.

## Reproduce and audit

Run from this extension in the existing parent checkout at pinned baseline `88646b33c4b4bd0d5e1d67abda3d8eda64f461b7` or a checkout preserving those exact immutable source artifacts. Use the original [`absent-object-abstention/requirements.txt`](../absent-object-abstention/requirements.txt): tested Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0, Linux x86_64 CPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest -v
python study.py --out fresh-results
python audit.py --out fresh-results
diff -qr results fresh-results
```

The analysis verifies both original frozen manifests and 18 listed artifacts plus the parent generator/config source fingerprints. The original renderer reconstructs 1,728 already archived scenes and masks in memory, checking every digest and all held-out pointer-hit labels against the prior decisions. No new scene assets are generated or saved; no predictor rerun. We derive the development hit labels, fit and seal the lookup, and only then regenerate/read test outcomes. All estimates are exact rational arithmetic, including weighted Brier and reliability/ECE. Independent `audit.py` separately reconstructs the same original labels, reassigns bins and computes exact probabilities, group metrics and reliability using normalized class weights and independent row summation. It checks 30 lookup rows, 90 metric rows, 900 reliability-bin rows, and 3,000 paired layout-cluster bootstrap draws with an independent scalar quantile calculation. Eight unit tests and a second entire calculation passed; all aggregate outputs byte-identical.

- [`results/lookup.csv`](results/lookup.csv) and `LOOKUP.sha256`: exact training-only bin counts/hits/probabilities frozen before reading test outcomes.
- [`results/metrics.csv`](results/metrics.csv): exact fractions for each estimator × training split × presence scenario × condition, counts, fallback and populated bins.
- [`results/reliability.csv`](results/reliability.csv): ten fixed bins per metric row, exact weighted fractions, including explicit empty bins.
- [`results/primary_bootstrap.json`](results/primary_bootstrap.json): descriptive paired Brier contrast and interval.
- [`results/coverage.json`](results/coverage.json): source/coverage checks and training lookup hash.

Only aggregate tables and original analysis code are included. The parent repository's original licenses and attribution remain authoritative, no new license grant. This independent portfolio artifact was prepared with automated development assistance; no peer review or external affiliation, natural-image calibration, language comprehension, causal or general performance claim is made.
