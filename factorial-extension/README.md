# Paired factorial visual grounding: isolating appearance-shift failures

**Original controlled synthetic research extension for Ankit Singh.** Prepared and tested with automated development assistance. This advances the public [v1 visual-grounding pilot](https://github.com/iiankitsingh/procedural-visual-grounding-pilot) with a new independent, paired factorial evaluation. It is an experimental classical-vision study, not a novel algorithm, learned perception model, benchmark ranking, paper, or an evaluation of a visual-language or frontier model.

## Research motivation

In the original pilot, a color-and-shape template predictor achieved 100% visible-target hits in clean scenes but only 56.67% for shifted clutter and 52.22% for shifted occluded clutter. Those conditions jointly changed rotations, illumination/channel gains, noise and partial occlusion, with different scene instances across conditions. They could not isolate which perturbation dominated.

The new study asks two specific questions. Which factors account for failure when the base layout is matched? Does adding a simple bank of rotated silhouette templates improve robustness without changing the original color segmentation, candidate ranking tie rule or pointing rule?

The exact [v1 pinned commit](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/commit/ad00315c30374b00cf8252d1f24bff7e251e626f) is recorded. Unmodified v1 source and protocol are copied for local reproducibility under `v1/` and their SHA-256 values match the published pretest manifest. The original public repository, protocol and evidence are not changed.

## Controlled design

The pre-specified [factorial protocol](PROTOCOL_FACTORIAL.md) and [configuration](config.json) define a new master seed and 18 reference combinations (six known colors × three known shapes). Each 128 × 128 RGB image contains one unique target and seven hard distractors. Two distractors share one attribute with the target (same color/different shape, same shape/different color) and five additional distinct combinations are selected. Centers, radii, object identities, background and prompt are shared across each base layout's 16 variants.

| Factor | Off | On |
| --- | --- | --- |
| Rotation (R) | Canonical shape | Independent noncircle polygon rotations within ±45° |
| Photometric (P) | Base RGB | Channel gains, light and wash (same transform across matched base's P-on variants) |
| Noise (N) | None | Independent Gaussian pixel noise (SD 9; same draw across N-on variants) |
| Occlusion (O) | Full target | Neutral strip, target fraction visible 56–79%; no distractor occlusion |

Four independent PCG64 streams determine angle draws, photometric transform, noise field and occluder side/desired fraction, apart from the base geometry stream. All generated draws are held fixed within a base; toggling a factor does not re-seed the other factors. For rotated targets, the same occlusion draw is applied to the changed target silhouette, so exact occluder geometry and visible fraction may vary when rotation interacts with occlusion. This is an intended interaction in the controlled rasterized design, not literal equivalence of target masks.

There are 36 development base layouts (two replicates per reference) and 72 fresh held-out layouts (four replicates per reference), 576 and 1,152 variants respectively. The entire experiment uses 108 distinct layouts and 1,728 synthetic scenes (3,456 predictions over two methods). None of the v1's 558 original image hashes are reused. No model is trained; there is no test-parameter selection, and neither palette nor target vocabulary is unseen.

Methods:

1. **Frozen v1 color+shape:** call the original frozen `v1.grounding.predict(..., "color_shape")` unchanged.
2. **Rotation bank:** same v1 color segmentation, normalized component silhouettes, component ranking by IoU plus size tie-break, nearest-centroid point and fallback. The only methodological extension is the maximum shape-template IoU over seven fixed angles: −45°, −30°, −15°, 0°, 15°, 30°, 45°. No test data is used to choose angles or thresholds.

Prediction is a separate entrypoint receiving only prompt manifests and RGB files. All predicted points and fallback flags are saved before annotation-based scoring. Full and visible masks are never inputs to the predictors. Both methods use the known synthetic-domain palette and shape templates.

The main metric remains visible-mask hit (integer point falls in the visible target). Secondary metric is Euclidean error normalized by the diagonal of a 128 × 128 image, using the same v1 reference-point convention. For paired diagnosis after prediction, an **oracle candidate-point hit** measures whether any proposed color component's own centroid-nearest point would have hit the target. The fraction of target-visible pixels covered by the union of candidate components is also reported. These ground-truth-aware diagnostics are not achievable model scores or information supplied to a predictor.

### Paired effects and uncertainty

For each base layout and factor, compute the mean binary hit difference between enabled and disabled, marginalizing equally over the remaining three factors. Pair interactions use the four-cell difference-in-differences, marginalizing remaining factors. The paired method difference compares bank and v1 on the same scene variants. Summaries average these base-level quantities across the held-out set.

For descriptive intervals, resample whole base-layout IDs within each color/shape reference, retaining all correlated variants and the paired method effects together (2,000 replicates, fixed seed 2026122702). The reported 95% percentile intervals are conditional on this synthetic sampling design and sparse four-layout-per-reference test population. They are not multiple-comparison-adjusted significance tests, and do not imply effects in real-world imagery.

## Executed findings

![Paired main effects and accuracy by shape](results/factorial_findings.svg)

### Overall held-out

| Method | Hits / 1,152 | Hit rate | Mean normalized error | Median error |
| --- | ---: | ---: | ---: | ---: |
| Frozen v1 | 889 | 77.17% | 0.0838 | 0 |
| Rotation bank | 1,053 | 91.41% | 0.0286 | 0 |

The rotation bank is higher by **14.24 percentage points** (descriptive paired 95% interval +10.76 to +17.62) across the same held-out scenes. This is a restricted comparison between two fixed methods, not a comparison to external systems. Development hit counts were 451/576 and 532/576 respectively.

| Isolated condition (R/P/N/O) | Frozen v1 /72 | Rotation bank /72 |
| --- | ---: | ---: |
| 0000: no perturbations | 72 | 72 |
| 1000: rotation only | 45 | 72 |
| 0100: photometric only | 69 | 69 |
| 0010: noise only | 72 | 72 |
| 0001: occlusion only | 71 | 72 |
| 1111: all four | 39 | 52 |

These selected condition rows are examples from the full balanced 16-cell factorial; the complete summary has every condition and shape stratum.

### Marginal paired main effects (percentage points)

| Factor | Frozen v1 estimate (95% descriptive interval) | Rotation bank estimate (95% descriptive interval) |
| --- | ---: | ---: |
| Rotation | −38.37 [−46.01, −30.73] | −11.28 [−14.93, −7.81] |
| Photometric | −4.34 [−7.99, −1.04] | −5.38 [−9.38, −1.74] |
| Noise | −0.17 [−0.87, +0.52] | −0.52 [−1.22, +0.17] |
| Occlusion | −4.69 [−8.16, −1.22] | −12.33 [−15.62, −8.68] |

**Finding 1. Rotation is the dominant marginal degradation for the original method under these particular factor ranges.** This is a controlled synthetic effect estimate, not causal generalization beyond this experiment. The rotated-bank method improves the paired hit rate by 27.78 pp when rotation is on and by 0.69 pp when it is off. By target shape, circles are unchanged (371/384 for each method), squares increase from 275/384 to 316/384, and triangles increase from 243/384 to 366/384. The observed improvement is specifically concentrated in rotated noncircle geometry.

**Finding 2. The bank trades off robustness under overlapping perturbations.** Its marginal occlusion degradation is larger, and its rotation × occlusion interaction is −21.18 pp [−28.12, −13.89]. Even with the bank, only 52/72 all-factor variants hit (72.22%). This is a useful remaining failure mode, not proof of why a particular shape is incorrectly selected. A rotation-invariant template is not an occlusion-invariant template.

### Diagnosing candidate versus selection failures

The target-component union covered an average 98.71% of visible target pixels and at least one candidate's centroid-nearest point hit in 1,128/1,152 held-out scenes (97.92%), identical for both methods because they share color segmentation. For actual misses:

| Diagnostic category | Frozen v1 misses | Rotation bank misses |
| --- | ---: | ---: |
| A hitting candidate point existed, but prediction missed | 239 | 75 |
| Components existed, but none had a hitting candidate point | 20 | 20 |
| No valid component | 4 | 4 |
| Total misses | 263 | 99 |

Most of the v1 misses in these fixtures were in the candidate-discrimination category, not absence of a usable candidate point. The bank reduced those missed opportunities while leaving the segmentation-driven diagnostics unchanged. This post-prediction oracle upper bound does not claim a practical method can identify the right candidate without annotations.

## Reproduce

Validated in Linux x86-64 cloud CPU with CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. No external images, models, paid APIs or GPU are required. Dependencies are pinned in `requirements.txt`; interpreter and actual versions are recorded in `results/metadata.json`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh run.sh
python3 render_report.py
```

The Linux-oriented entrypoint first runs unit tests and verifies the corrected freeze file, then generates dev images, predicts from RGB and prompt only, scores dev, generates held-out images, predicts, scores, summarizes and audits. Full-resolution rasters and binary masks regenerate in the local `workdata/` directory. This archive intentionally contains compact exact manifests, not thousands of bulk raster files; masks/images can be regenerated for independent use. The primary figures are generated from actual output tables by the separate post-evaluation plotting script.

The initial run completed all model predictions and numeric outputs but the independent audit rejected noncanonical raw boolean-mask storage hashes. Logical pixels were equal; the integrity-only correction hashes uint8 0/1 masks and adds a regression. See [AUDIT_FIX.md](AUDIT_FIX.md) and the historical freeze/code and numerical hash evidence. No seed, factor, model, threshold or analysis choice changed after the initial outcomes. Original numeric artifact digests match the corrected rerun, including predictions, scores, summary and paired effects. Seven unit tests and the independent all-image/prediction integrity audit pass. The report/plotter are post-evaluation descriptions, not predictor code.

### Artifact map

- `factorial.py`, `audit.py`, `test_factorial.py`: generator, prediction-only stage, after-prediction score/diagnostics, stratified statistics and audit.
- `v1/`: exact frozen user-project source/protocol/manifest and 558 prior image digests for independence audit.
- `PRE_AUDIT_CODE/`, `FROZEN_FACTORIAL_PREAUDIT.sha256`, `PRE_AUDIT_RESULTS.sha256`, `AUDIT_FIX.md`: first freeze and mask hash-integrity correction.
- `results/*_prompts.jsonl` and `*_annotations.jsonl`: all 1,728 scene manifests, original image checksums, mask digests and factor metadata.
- `results/*_predictions.csv`, `*_scores.csv`: all 3,456 predictions and independent post-evaluation score records.
- `results/summary.csv`, `paired_effects.csv`, `audit.json`, `metadata.json`: condition/shape strata, paired effects/interactions with descriptive intervals, verified counts and environment.
- `results/factorial_findings.svg`, `render_report.py`: generated figure and renderer; optional raster preview is not a primary research artifact.

### Limitations and the next research question

The images intentionally contain simple known color/shape combinations, a fixed spatial grid, unique target references and a narrow perturbation design. The classical methods exploit known palette and template families; no VLM, human perception, compositional novelty, real-image accuracy, latency benchmark, cross-dataset ranking or 3D result was evaluated. Fixed perturbation strengths differ in their visual difficulty and are not comparable units of degradation. The intervals are descriptive for a small fixed design; cluster resampling accounts for within-layout dependence but does not sample realistic image populations.

The remaining rotation × occlusion interaction suggests a specific next test: compare whole-shape template matching with part-aware candidate scoring on fresh paired layouts, and separately test target-only versus distractor-only rotation. Those would need new frozen protocols and seeds. We should not retune this now-observed holdout to improve its headline percentage.
