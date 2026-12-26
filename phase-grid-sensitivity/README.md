# Equal-size coordinate grids: anchoring and shared-phase sensitivity

This geometry-only study uses the same pinned, publicly available annotation rectangles as the previous [aspect-aware audit](../aspect-aware-coordinate-codebook/). It keeps exactly N² coordinate pairs and compares a square endpoints grid with a midcell grid and a family of uniformly shifted grids. It is not model accuracy, a new benchmark leaderboard result, or a claim of scientific novelty.

## Frozen method

See [PROTOCOL.md](PROTOCOL.md) for the protocol fixed before evaluation, source inclusion and primary endpoint. N=S+1, with 4 scales and 4 pixel tolerances. Endpoints use i/(N−1); midcell and uniform phases use (i+u)/N. **Clarification:** counts are matched exactly, but endpoint spacing 1/(N−1) differs from midcell/phase spacing 1/N. Thus endpoint versus midcell changes both spacing and anchoring rather than a pure translation. Only comparisons inside the shifted family have identical spacing. A single shared uniformly distributed phase pair applies to every box; this is a mathematical sensitivity distribution, not an observed error model. Closed edges are kept for deterministic checks; histogram quantiles integrate positive-measure cells rather than isolated boundary alignments.

## Primary endpoint: S=100, ±4 pixels tolerance

| Corpus | Endpoint | Midcell | Gains/losses | Shared phase expected | 5th–95th percentiles | Essential min–max |
|---|---:|---:|---:|---:|---:|---:|
| ScreenSpot-Pro (n=1,580) | 1,152 | 1,149 | 159 / 162 | 1,161.41 | 1,136–1,190 | 1,116–1,207 |
| OSWorld-G (n=470) | 394 | 394 | 21 / 21 | 387.02 | 378–395 | 374–400 |

The net midcell change is small, but 321/1,580 ScreenSpot boxes (20.32%) and 42/470 OSWorld boxes (8.94%) switch representability. In ScreenSpot, icon targets improve 328→348/603 while text targets fall 824→801/977; the signed net hides the different subsets. Expected phase coverage rises by 9.41 targets in ScreenSpot but falls by 6.98 in OSWorld compared with endpoints, so there is no universal advantage. Phase variation is non-negligible at a constant coordinate-pair budget.

Shared phase standard deviation in target count is 16.76 vs 13.15 under hypothetical independent phase choices per ScreenSpot target (~27.4% higher); OSWorld 5.64 vs 4.53 (~24.6% higher). These correlations reflect the fixed corpus geometry and common phase. They are not sampling confidence intervals, estimates of model variance, or evidence for selecting an optimal phase on future data.

Sensitivity at ±4px:

| Corpus / S | Endpoints | Midcell | Phase mean | Gains / losses |
|---|---:|---:|---:|---:|
| ScreenSpot 20 | 188 | 183 | 204.72 | 138 / 143 |
| ScreenSpot 50 | 616 | 642 | 637.96 | 258 / 232 |
| ScreenSpot 200 | 1,470 | 1,466 | 1,472.05 | 53 / 57 |
| OSWorld 20 | 109 | 120 | 121.94 | 54 / 43 |
| OSWorld 50 | 281 | 277 | 283.67 | 47 / 62 |
| OSWorld 200 | 424 | 423 | 424.24 | 9 / 10 |

See full [summary](results/summary.csv) and [phase histogram](results/phase_histogram.csv). At S=50 ScreenSpot changes status for 490/1,580 boxes even though midcell coverage improves by 26. Same counts are not interchangeable across different coordinate mappings.

## Validation and reproduction

Six tests include 700 randomly generated small-grid direct-oracle checks and 20 small exact brute-force phase partitions. All 65,600 actual endpoint/midcell outcomes match independent integer-enumeration checks; 384 global phase probes match a separate direct-count method, none on grid breakpoints. Exact rational per-target expectation agrees with the weighted phase histogram to 1e-8 absolute count; mass agrees with 1 to 1e-10. Float64 is used only for the integration weights/stats. Two full runs produce byte-identical aggregate files. Existing input data rights and repository code license apply; no raw annotation or screenshot redistribution or new data licensing.

Python 3 and NumPy 2.3.5 (the exact tested version):
```sh
sha256sum -c FROZEN.sha256
python fetch.py /tmp/phase-grid-inputs
python -m unittest -v
python study.py /tmp/phase-grid-inputs /tmp/phase-grid-results
diff -r results /tmp/phase-grid-results
```
The data loader is reused from this repository's previously published aspect-aware audit. Sources: [ScreenSpot-Pro paper](https://arxiv.org/abs/2504.07981), [pinned dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa), [OSWorld-G pinned rectangles](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json). Rounding, actual click interfaces, model behavior and learned target distributions remain unmeasured.
