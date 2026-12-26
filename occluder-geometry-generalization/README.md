# Occluder geometry generalization: a frozen partial-silhouette bank fails beyond edge cuts

## Abstract

Can a previous synthetic improvement survive a change in how an object is hidden? This fresh matched-layout replication uses the published canonical, rotation-only and partial-silhouette ranking methods without modification or retuning. On the original vertical-edge occlusion control the partial bank improved hit rate by **22.22 percentage points**. Across five alternate occluder geometries, its hit rate instead fell from **444/720 (61.67%) to 322/720 (44.72%)**, a paired decrease of **16.94 pp** (descriptive layout-cluster 95% interval −22.64 to −11.81 pp). This contradicts the pre-specified expectation of a smaller positive gain. The earlier partial-shape improvement is specific to the geometric prior tested, not a general solution for arbitrary occlusion.

## Design

The source is pinned to [b68dbd3](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/tree/b68dbd320f0b577590a871d86865db0a059c2b00). The pre-scoring [protocol](PROTOCOL.md) fixes master seed 2026122709, 72 new layouts (four per known color/shape combination), two matched appearances, and seven occlusion conditions, all with rotation enabled. This yields 1,008 original synthetic scenes and 3,024 predictions. The alternate geometries include horizontal edges, two diagonal directions, a central horizontal band, and a centered disk. Target visibility averages 67.50–67.81% across all six occluded geometry strata, reducing (not eliminating) visibility confounding. Original base geometry, rotation, photometric and noise streams are unchanged apart from the fresh seed. The original vertical-edge occluder and all three prediction methods were reused from hash-verified source.

Predictions were completed and SHA-256 sealed before scoring opened masks or annotations. The hit metric is direct membership of the predicted point in the visible target mask. The candidate-point oracle is a diagnostic, not a predictor. Percentile intervals resample all paired conditions of each base layout within its reference (5,000 draws); these describe conditional uncertainty in a small synthetic study, not formal multiple-comparison-adjusted inference.

## Results

Each geometry has 144 matched images (72 layouts × two appearance settings).

| Geometry | Canonical hits | Rotation bank hits | Partial bank hits | Paired change |
|---|---:|---:|---:|---:|
| None | 93 | 141 | 127 | −9.72 pp |
| Vertical edge (control) | 88 | 107 | 139 | **+22.22 pp** |
| Horizontal edge | 86 | 101 | 71 | −20.83 pp |
| Diagonal x+y edge | 82 | 89 | 71 | −12.50 pp |
| Diagonal x−y edge | 84 | 96 | 60 | −25.00 pp |
| Central horizontal band | 102 | 94 | 82 | −8.33 pp |
| Centered disk | 46 | 64 | 38 | −18.06 pp |
| **All alternate geometries (720)** | **400** | **444** | **322** | **−16.94 pp** |
| All scenes (1,008) | 581 | 692 | 588 | −10.32 pp |

![Paired hit-rate differences](results/paired_effects.svg)

- The negative result is not caused merely by poor candidate-point availability: under alternate occluders the diagnostic oracle finds a visible candidate point for 701/720 scenes (97.36%), while the partial bank hits 322. This is consistent with selection failures, not proof of a universal segmentation mechanism.
- Part-aware ranking harms all five alternate strata: 9 gained versus 131 lost hits relative to rotation bank. The largest decrease is diagonal x−y. The central horizontal band fragments all 144 visible targets but has the smallest incremental decrease of the five alternatives. The centered disk has the lowest absolute partial-bank hit count (38/144). Thus the secondary expectation that central cuts are uniformly worse than edge cuts is not supported.
- Alternate occlusion squares lose 47 of 83 rotation-bank hits with no gains; triangles lose 82 and gain 9 (165→92/240); circles change 196→194/240. The negative effect appears with both matched appearances (clean: −17.22 pp; stressed: −16.67 pp).
- The no-occlusion control also loses 14 hits. The additional template bank can introduce ambiguous matches even when no target is hidden. The vertical control reproduces a different direction of effect: 32 gains, zero losses (107→139/144), with descriptive interval +15.28 to +29.17 pp.

## Reproduce

Requirements match the existing frozen repository environment: CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. One CPU thread per run; no external imagery, model, GPU, paid endpoint or private data.

From this extension directory, with a separate clone of the pinned source:

```bash
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git /tmp/ocgeom-source
git -C /tmp/ocgeom-source checkout b68dbd320f0b577590a871d86865db0a059c2b00
python -m venv /tmp/ocgeom-venv
. /tmp/ocgeom-venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 Pillow==13.0.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c FROZEN.sha256
python -B -m unittest -v
for stage in generate predict score summarize; do
  python -B experiment.py "$stage" --source /tmp/ocgeom-source --output /tmp/ocgeom-fresh
done
python -B audit.py --source /tmp/ocgeom-source --output /tmp/ocgeom-fresh
python -B make_figure.py /tmp/ocgeom-fresh/results
diff -qr results /tmp/ocgeom-fresh/results
sha256sum -c SHA256SUMS
```

No raster files are distributed: compact annotations, prompts, results and digests document deterministic regeneration. Four targeted unit tests passed. The independent audit verified all 1,008 image/full-mask/visible-mask digests, 72 fresh layout digests against earlier known geometry digests, all 3,024 direct hits and point distances, reconstructed target geometry and integer centroid selection, unchanged distractors, balanced references, and all 28 summary strata. Disjointness: 0 overlapping image hashes against 4,590 earlier images, 0 overlapping layout hashes against 252 distinct earlier layout digests. See [VALIDATION.txt](VALIDATION.txt) for replay details and the interrupted computer session.

## Limitations

This controlled 2D synthetic experiment uses a known palette, three shapes, exact target references, nonoverlapping distractors, and simple neutral occlusion; it does not test natural images, unrestricted language, unseen classes, a learned model, realistic occluder textures, external data, or real-world accuracy. No claim of algorithm novelty, leaderboard status, affiliation or peer review. Geometry and perturbation choices are finite; the interval is descriptive. Do not tune the frozen methods on this set. A separate future protocol could build a training-only occluder-agnostic shape model and evaluate it on another fresh, geometry-disjoint holdout.

Prepared with automated development assistance. See [LICENSE_SCOPE.md](LICENSE_SCOPE.md); all prior studies remain untouched.
