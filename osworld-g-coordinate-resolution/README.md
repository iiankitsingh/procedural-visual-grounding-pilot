# Coordinate resolution and the geometric ceiling of OSWorld-G

**A reproducible geometry audit using real benchmark annotations, not model predictions.** This extension asks how many of the official GUI targets can be expressed on a normalized integer coordinate grid, and how sensitive a target-center oracle is to one grid-unit perturbation. It complements the repository's synthetic visual-pointing studies with the publicly available OSWorld-G target geometry.

## Results

The pinned benchmark contains 564 examples: 470 rectangles, 40 polygons and 54 refusal examples. The table includes all 510 positive targets. No screenshots, model inference, leaderboard predictions or real-user data are required.

| Normalized scale | Grid-representable positive targets | Upper limit due to representation alone | Center rounded to grid | Correct among nine center-neighbor positions |
|---:|---:|---:|---:|---:|
| 10 | 76 / 510 | 14.90% | 76 / 510 | 132 / 4,590 |
| 20 | 183 / 510 | 35.88% | 183 / 510 | 398 / 4,590 |
| 50 | 393 / 510 | 77.06% | 393 / 510 | 1,315 / 4,590 |
| 100 | 479 / 510 | 93.92% | 479 / 510 | 2,771 / 4,590 |
| 200 | 500 / 510 | 98.04% | 500 / 510 | 4,016 / 4,590 |
| 500 | 506 / 510 | 99.22% | 506 / 510 | 4,467 / 4,590 |
| 1000 | 510 / 510 | 100.00% | 510 / 510 | 4,554 / 4,590 |

The normalized thousandths format used by the proposed OLMo-Eval unified point parser has **no representationally impossible positive targets** in this annotation revision. An idealized integer-percent grid does: 31 targets lack any valid point at scale 100, compared with four at scale 500. Even at scale 1000, 36 of the 4,590 one-step center-neighbor perturbation trials miss; representability is not equivalent to perfect localization. Center-neighbor positions outside the coordinate domain count as misses.

These are upper limits for a hypothetical oracle with access to the annotation, not empirical model scores. Scale 10–500 are counterfactual grid resolutions, not claims about another model's format. Refusals are deliberately excluded rather than counted as automatically correct.

## Geometry and numerical checks

- The official inclusive rectangle and half-open polygon rules are evaluated using image-scaled grid coordinates. A separately implemented rational scanline count uses the exact serialized decimal geometry; a vectorized float64 enumeration uses the official floating-point convention. At scale 1000 eight rectangles have different counts of boundary grid points, but no change in target representability. At scale 100 one additional target is unrepresentable under decimal-exact arithmetic (478 vs 479); the main table uses the official floating convention.
- Across all seven scales, 31,651 in-domain rounded-center/neighborhood coordinates were independently checked against the actual official OSWorld-G evaluation predicate and the proposed OLMo-Eval click predicate: zero disagreements. All 4,590 scale-1000 positions also passed through the actual pinned coordinate parser and matched the expected pixel coordinates.
- Six focused tests pass, including exact rational boundaries, concave polygons, a thin unrepresentable target and clipping to the allowable grid. A second full analysis produced an identical summary CSV.
- This is a fixed finite benchmark geometry audit. It does not estimate generalization, claim statistically significant model improvements, or propose replacing official scores. No calibration to predictions or tuning of the input benchmark occurred.

## Reproduce

Use Python 3.12 and the pinned NumPy version. Run from this directory:

```bash
python -m pip install -r requirements.txt
python fetch_inputs.py /tmp/osworld-g-pinned
python -m unittest -v test_study
python study.py /tmp/osworld-g-pinned/annotations.json reproduced.csv
cmp summary.csv reproduced.csv
python audit.py /tmp/osworld-g-pinned
```

The fetcher pins and checks every reference's SHA-256. The audit compiles only the selected pure scoring and parsing functions from these verified references, not their full modules. No raw benchmark records, screenshots, or third-party reference source are distributed here. The public source stays under its own license; the new analysis code follows this repository's existing code license.

## Sources

- [Official OSWorld-G annotations, pinned revision](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/benchmark/OSWorld-G.json)
- [Official scoring implementation](https://github.com/xlang-ai/OSWorld-G/blob/daa6bd8e0e629f0917ad2984df930bf0bd967540/evaluation/eval.py)
- [OLMo-Eval pointing benchmark proposal #431](https://github.com/allenai/olmo-eval/pull/431) and [pinned parser](https://github.com/allenai/olmo-eval/blob/cee14eda9f9fb8d99376e8756dbd8a7fba2414e1/src/olmo_eval/evals/vision/scoring/count_parsing.py). This independent analysis does not imply affiliation or acceptance by either project.
- [Frozen protocol](PROTOCOL.md), [validation-only deviation](DEVIATIONS.md), [complete aggregate results](summary.csv), [audit result](validation.json).
