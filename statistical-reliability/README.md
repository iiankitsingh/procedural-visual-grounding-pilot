# Why repeated visual-grounding scenes do not count as independent evidence

**Retrospective statistical reliability study** of Ankit Singh's previously published synthetic visual-grounding experiments, with a new independent simulation. Prepared with automated development assistance. No model was trained or rerun, no benchmark scores were altered, and this is not peer-reviewed or a real-world model-performance claim.

## Research question

Do correlated variants of the same scene make an ordinary confidence interval look too precise? Are the gains of the fixed rotation-template method consistent across the two previously published, independent layout seeds? The original reports already correctly used stratified layout-cluster resampling; this audit quantifies the cost of ignoring that design, pools the compatible replications, and contrasts the result with a fresh controlled simulation.

## Findings from frozen results

| Study | Matched scenes / layouts | Paired improvement | Row-independent interval (illustrative, inappropriate here) | Design-aware interval | Width ratio |
|---|---:|---:|---:|---:|---:|
| Factorial | 1,152 / 72 | +14.24 pp | +12.07 to +16.41 | +10.76 to +17.45 | 1.54× |
| Oracle replication | 1,152 / 72 | +16.93 pp | +14.67 to +19.18 | +14.15 to +19.44 | 1.17× |
| Equal-seed pooled | 2,304 / 144 | **+15.58 pp** | +14.06 to +17.19 | +13.41 to +17.62 | **1.35×** |

The reported pooled gains come from 375 corrected predictions, 16 regressions and 1,913 ties. Across 144 layouts, 67 improved, 4 declined, 73 tied. The leave-one-layout-out pooled estimate remains between +15.30 and +15.87 pp. The two-seed difference is +2.69 pp, descriptive cluster interval −1.56 to +6.94 pp; this is consistent with a range of replication differences, not proof of equivalence. Pooled gains are shape-specific: circles unchanged, squares +13.41 pp, triangles +33.33 pp. The two designs share the original known color vocabulary, so this is not an unseen-category generalization study.

A separate paired reanalysis of the frozen 120-scene SigLIP selection found 90 both-correct scenes, 13 both-wrong, 12 SigLIP-only hits and 5 classical-only hits. The +5.83 pp difference has a condition-stratified descriptive interval from 0 to +11.67 pp, and performance varies by perturbation. This does not justify a general superiority claim or a formal hypothesis test. The SigLIP results are not pooled with the factorial study.

## Independent simulation

In a stylized evaluation with 144 independent layout clusters and 16 paired binary-outcome differences per cluster, the same marginal mean improvement (+15 pp) was simulated 2,000 times in each of four dependence regimes (8,000 datasets). Normal nominal 95% intervals were constructed with the two variance estimators.

| Cluster dependence | Row-iid coverage | Cluster coverage | Empirical SE ratio | Analytical SE ratio |
|---|---:|---:|---:|---:|
| Independent | 94.95% | 94.65% | 1.00× | 1.00× |
| Dirichlet concentration 50 | 91.15% | 94.50% | 1.13× | 1.14× |
| Concentration 10 | 80.80% | 95.00% | 1.53× | 1.54× |
| Concentration 2 | **57.80%** | **95.05%** | 2.45× | 2.45× |

For the strongest dependence case, the Monte Carlo standard error of the row-iid coverage estimate is 1.10 percentage points. Simulated cluster distributions are deliberately stylized and not fitted to real model outputs; preserving layout clusters is the lesson, not that these coverage numbers transfer to natural imagery or every benchmark. For the actual synthetic benchmark the design-aware pooled interval is 34.7% wider than the naive one.

## Reproducibility

- Read-only inputs were matched byte-for-byte against three original source manifests at [the pinned project revision](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/tree/940ec86a87d6d62644cc9a039166da8266ad8687).
- Protocol fixed before inspecting individual score outcomes. Published aggregate results were already known, so this is a retrospective audit, not independently registered confirmatory research.
- Five unit tests and an independent standard-library aggregation audit passed; two clean output-directory invocations reproduced both derived result files byte-identically.
- Source score files are not copied into this package. The original repository's licensing notices remain authoritative: code MIT, scoped synthetic dataset CC BY 4.0, result files subject to each extension's specific license notice. The original software and documentation in this extension use the repository MIT License; the original derived results are licensed under CC BY 4.0 (see LICENSE_SCOPE.md). No pretrained weights or third-party images redistributed.

```sh
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git source
git -C source checkout 940ec86a87d6d62644cc9a039166da8266ad8687
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5
sha256sum -c FROZEN.sha256
python -m unittest -v
python analyze.py --source source --output fresh_results
python audit.py --source source --results fresh_results
```

The intervals are conditional descriptive percentile intervals for a tiny synthetic set (four layouts per seed/reference stratum), not multiplicity-adjusted tests, external validation, or general-population estimates. The simulation uses normal rather than bootstrap intervals specifically to isolate the variance-estimation effect.
