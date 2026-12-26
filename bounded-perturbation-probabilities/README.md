# Bounded perturbations: exact geometric containment probabilities

The earlier [aspect-aware codebook audit](../aspect-aware-coordinate-codebook/) and [shared-phase audit](../phase-grid-sensitivity/) assessed whether a grid could represent a target robustly under any displacement within a fixed pixel radius. This complementary audit asks how much that binary metric conceals when a **hypothetical** symmetric error distribution is assumed. It is neither measured pointer behavior nor model accuracy, a leaderboard result, or a scientific novelty claim.

## Frozen design

[PROTOCOL.md](PROTOCOL.md) specifies the design before evaluating the source annotations. The same finite corpora and coordinate grid used in the earlier audits are retained. Each visible rectangle is assigned its nearest-midpoint grid coordinate on each axis; the oracle has full annotation access. For an error independently sampled per axis from either uniform or symmetric triangular distributions on the same support ±r, containment probability is the product of the one-axis distribution mass inside the rectangle. There is no coordinate clipping after perturbation. All main probabilities are computed with exact rational arithmetic.

Why midpoint rounding is optimal here: at a fixed interval width, the mass of a symmetric unimodal density is non-increasing with the absolute distance of the interval midpoint from the density center. The nearest available grid point minimizes this distance; separability permits independent axis choices. Uniform density can have ties or a flat maximum. The triangular distribution peaks at zero, but its smaller tails do not guarantee an improvement for a grid point outside the rectangle. This is an oracle-bound comparison, not a decoder available without ground truth.

## Primary endpoint: scale 100, radius 4 pixels

| Corpus | Worst-case robust | Zero probability | Intermediate probability | Uniform mean | Triangular mean |
|---|---:|---:|---:|---:|---:|
| ScreenSpot-Pro (1,580) | 1,152 (72.91%) | 54 | 374 | 87.97% | 89.10% |
| OSWorld-G (470) | 394 (83.83%) | 8 | 68 | 92.79% | 93.51% |

Worst-case non-robust does not necessarily mean zero expected containment: the 428 non-robust ScreenSpot rectangles have hypothetical uniform mean containment of 55.58%; the 76 non-robust OSWorld rectangles have 55.43%. A triangular shape at the same bounded radius changes these means to 59.78% and 59.88%.

A more concentrated distribution is not universally superior for a particular rectangle. At S100,r4, triangular probability rises on 267 ScreenSpot targets, falls on 92, and ties on 1,221; on OSWorld, the counts are 50,18,402. At the coarse S20,r4, the triangular mean is actually slightly lower for ScreenSpot (17.73% vs 17.76%). At S200,r4, all targets in both corpora have positive probability but some remain non-robust. The choice of worst-case, expected-case, and hypothetical error shape materially changes the reported metric without any change to the codebook or model.

ScreenSpot icons versus text at S100,r4: worst-case robust 328/603 vs 824/977, expected uniform 76.95% vs 94.77%; these are descriptive strata, not a causal finding. All radii (2,4,8), four scales, and both distributions appear in [summary.csv](results/summary.csv).

## Validation and reproduction

Five unit tests, including 180 seeded synthetic rectangles with 360 exact exhaustive two-dimensional oracle comparisons. Independent vectorized direct-area integration enumerates all possible one-axis coordinates for each of 49,200 real rectangle/scale/radius/distribution combinations; maximum absolute discrepancy 8.19e-14. Another 24,600 exact checks reproduce prior binary rectangle erosion for probability-one. Both runs are byte-identical. Python 3.12, NumPy 2.3.5 tested; all other core operations use the standard library.

```sh
sha256sum -c FROZEN.sha256
python fetch.py /tmp/jitter-grid-inputs
python -m unittest -v
python study.py /tmp/jitter-grid-inputs /tmp/jitter-grid-results
diff -r results /tmp/jitter-grid-results
sha256sum -c ARTIFACTS.sha256
```

The pinned [ScreenSpot-Pro dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa) ([paper](https://arxiv.org/abs/2504.07981)) and [OSWorld-G annotations](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json) are checksum-verified via the reused loader/fetcher. The sources and exclusions match the earlier two-corpus audit: 1,580 in-bounds ScreenSpot rectangles, one excluded; 470 positive OSWorld rectangles (two clipped, 40 polygons and 54 refusals excluded). Existing repository code license applies; no source annotations or screenshots are redistributed and no new dataset license is granted.

Limitations: these are fixed-corpus geometric quantities under invented continuous independent error distributions, not empirical probabilities of an actual click/interface/decoder. Correlated errors, discretization, model behavior, calibration from observed errors, and generalization to other corpora remain unmeasured.
