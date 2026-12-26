# Bounding-box coordinate quantization: decoder loss versus codebook limits

A geometry-only extension to the [coordinate-grid research](../phase-grid-sensitivity/). We apply equal-size endpoint coordinate grids to visible annotated rectangles and ask how much intersection-over-union (IoU) a box encoded with two integer-coordinate corners can achieve. ScreenSpot-Pro and OSWorld-G are originally *pointing* tasks; this is a diagnostic on their rectangle geometry, not an official score, model run, detection benchmark, or claim of scientific novelty.

## Method fixed before evaluation

[PROTOCOL.md](PROTOCOL.md) fixes four scales S=20,50,100,200; the same S+1 points per axis, and exactly the same set of valid corner pairs for all three methods. Nearest rounds each endpoint, treating zero-width/height boxes as invalid (IoU=0); outward rounding encloses each visible annotation; the oracle chooses the maximum-IoU valid box among endpoint brackets using the annotation. The **oracle is an unattainable model-independent geometry ceiling**, not a decoder available without the true rectangle. All methods compare against the same visible rectangle and grid; no tuning or per-corpus adaptation.

IoU is intersection area divided by union area. Holding the other axis fixed, moving a predicted endpoint toward its corresponding true endpoint improves or preserves IoU: reducing excess area outside the truth decreases the union, while increasing overlap inside the truth adds to the intersection. More formally, with the other-axis overlap v and predicted height H, expanding inside the target by dx adds v*dx to intersection and H*dx to predicted area. The sign of the IoU improvement is determined by v*(true area + predicted area) - H*intersection, which is positive for nonempty overlap because the predicted width is at least the overlapping width. Hence a maximum with positive overlap can be achieved using the grid points immediately bracketing each true boundary. The full-codebook independent search below directly verifies the optimum for every tested rectangle.

## Primary result: S=100, IoU ≥ 0.5

| Corpus | Nearest corners | Outward corners | Best representable box | Invalid nearest boxes |
|---|---:|---:|---:|---:|
| ScreenSpot-Pro (n=1,580) | 1,030 (65.19%) | 529 (33.48%) | 1,076 (68.10%) | 150 |
| OSWorld-G (n=470) | 376 (80.00%) | 254 (54.04%) | 390 (82.98%) | 32 |

The best-box oracle eliminates invalid boxes but rescues only 46 ScreenSpot and 14 OSWorld targets at the primary threshold: +2.91 and +2.98 percentage points, respectively, with no losses. At IoU≥0.75, it rescues only two ScreenSpot targets and none in OSWorld at S100. This suggests most remaining overlap failures at this resolution are a **codebook limitation**, not merely an avoidable nearest-rounding error, for these two finite annotation corpora.

Outward rounding achieves exactly 100% target-area containment (by construction) but expands boxes: mean predicted/true area ratio 2.94× ScreenSpot and 2.45× OSWorld. At the primary threshold it loses 515 and gains 14 ScreenSpot successes; OSWorld loses 122 and gains zero relative to nearest. A tight localization criterion and full containment reward different behaviors.

Mean IoU nearest→oracle: 0.531780→0.567709 ScreenSpot, 0.636465→0.659480 OSWorld. ScreenSpot icons: only 248/603 (41.13%) have a representable IoU≥0.5 box versus 828/977 (84.75%) text rectangles. These strata are descriptive and not a controlled causal comparison.

| Scale | ScreenSpot nearest / oracle | OSWorld nearest / oracle |
|---:|---:|---:|
| 20 | 17 / 17 | 63 / 63 |
| 50 | 365 / 378 | 220 / 229 |
| 100 | 1,030 / 1,076 | 376 / 390 |
| 200 | 1,459 / 1,490 | 445 / 449 |

Increasing S improves the best-box geometric ceiling here; it also greatly increases the valid-box codebook size, so this is not a free gain or a measured inference-time tradeoff. Full [metrics](results/metrics.csv), [paired gains and losses](results/paired.csv), [audit](results/audit.json), and [independent full-codebook audit](results/independent-full-codebook-audit.json) contain all pre-specified conditions.

## Verification

Six unit tests, including 160 exact exhaustive small-grid cases, and 24,600 independent NumPy IoU/coverage/area-ratio checks plus 8,200 exact dominance checks on real annotations. As an additional audit after the frozen primary run, a separate algorithm enumerates *all* axis intervals by width and computes their maximal overlap; for each width/height pair predicted area is fixed, so maximal intersection also maximizes IoU. It independently searches the entire box codebook for all 8,200 real annotation/scale combinations. Its optimum agrees to maximum absolute IoU delta 2.28e-14. The two primary and additional-audit runs produced byte-identical aggregate output. All threshold counts are exact rational calculations. Float cross-check tolerance is absolute 1e-10 for IoU and coverage; for predicted/true area ratio the implementation scales tolerance by max(1, ratio), a numerical clarification of the frozen protocol. The function named `median_decimal` actually computes the arithmetic mean (sum divided by count), as specified; no median is reported.

Formatting note: [FROZEN-before-format.sha256](FROZEN-before-format.sha256) preserves the pre-evaluation manifest. After the runs, one redundant trailing blank line in the reused loader was removed for repository whitespace checks; AST equality verified. [FROZEN.sha256](FROZEN.sha256) reflects the otherwise identical normalized files. Replayed again with normalized loader before packaging.

## Reproduce

Python 3.12 and NumPy 2.3.5, reuse the pinned public annotations or download them with the checksum-validating fetcher. No screenshots, instructions, raw annotation records, or individual geometry are redistributed.

```sh
sha256sum -c FROZEN.sha256
python fetch.py /tmp/bbox-grid-inputs
python -m unittest -v
python study.py --data /tmp/bbox-grid-inputs --out /tmp/bbox-grid-results
python independent_max_iou_audit.py --data /tmp/bbox-grid-inputs --out /tmp/bbox-grid-results/independent-full-codebook-audit.json
diff -r results /tmp/bbox-grid-results
sha256sum -c ARTIFACTS.sha256
```

Source manifests and inclusion follow the earlier studies: 1,580 valid ScreenSpot-Pro rectangles (one excluded), 470 OSWorld-G visible positive bounding boxes (two clipped, 40 polygons and 54 refusals excluded). Sources: [ScreenSpot-Pro pinned dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa), [paper](https://arxiv.org/abs/2504.07981), [OSWorld-G pinned annotations](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json). Existing repository code license applies; source rights remain with their owners. No new data-license grant. Fixed corpus geometry, axis-aligned rectangles only; learned decoding, actual prediction quality, mobile interfaces, and real-world generalization remain untested.
