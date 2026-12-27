# Synthetic Visual Grounding Pilot: Pointing under appearance shift and occlusion

## Abstract

Visual grounding asks a system to locate an object described by a reference. This original, controlled 2D benchmark tests whether a deterministic classical computer-vision pipeline can identify a color-and-shape target among hard distractors and point to a visible pixel. A fixed-seed generator produced 558 synthetic scenes (108 clean development, 450 held-out test); each scene carries a structured reference prompt and separate full/visible target masks. We compared a blind image-center control, a color-only connected-component baseline, and a color-plus-shape template-matching baseline. The color-plus-shape method hit 81.56% of visible test targets overall, but fell from 100% in clean scenes to 56.67% under appearance shift and 52.22% under combined shift and occlusion. This exposes a useful failure mode despite perfect clean-scene performance. It is an educational experimental pilot, not a learned vision-language model or claim of a new algorithm.

![Held-out scene examples](results/examples.png)

## Questions and pre-specified design

- Does compositional shape matching improve upon color-only segmentation when the scene deliberately contains same-color and same-shape hard negatives?
- Does clean performance survive distribution shift in appearance and visibility?
- What error patterns remain across target shape and condition?

The fixed protocol is in [PROTOCOL.md](PROTOCOL.md). RGB images (128×128) are procedurally rendered with six colors and three shapes, creating 18 target references. In each scene, the target color/shape pair is unique. A same-color different-shape object and a same-shape different-color object are guaranteed; other distractors are distinct combinations. Scene positions, radii and distractors vary by seed. Clean sparse means 3 distractors; all cluttered settings have 7. Shifted scenes rotate noncircular shapes, vary channel gains/illumination, wash toward neutral, and add independent pixel noise. Occluded scenes contain a neutral block covering a vertical strip of the target, intentionally leaving 56–79% of the full object's pixels visible. It does not cover any distractor.

Development contains only clean sparse and clean cluttered scenes (54 each). Held-out test contains 90 scenes in each of five conditions. Every condition has balanced target references. The split seed and ID are separate; an independent audit verifies no exact image duplicates across all 558 scenes. The same color-and-shape combinations occur in both splits, so this is a test of scene instances and appearance conditions, not unseen concepts or compositional vocabulary. The implementation and protocol checksums are recorded in `FROZEN_BEFORE_TEST.sha256`.

## Evaluation

Prediction input is an RGB image and a reference of the form "Point to the red triangle." The baseline is never given a scene ID, condition, target mask, target coordinates, object list, or ground-truth metadata. All predictions are generated and saved before evaluation reads the annotation manifest.

- **Blind center:** always predicts the center integer pixel.
- **Color only:** chromaticity nearest-palette segmentation with fixed rejection thresholds, 8-connected components, and a largest-component selection rule. Points to the component pixel nearest its centroid.
- **Color + shape:** same color components, but selects by maximum intersection-over-union against a canonical shape silhouette after bounding-box normalization. Points to the selected component pixel nearest its centroid. No learning or optimization on the test set; color prototypes and templates are a deliberately known synthetic-domain prior.
- Both image-based baselines fall back to the image center if no valid color component is available.

The primary metric is the hit rate: integer predicted pixel lies within the *visible* target mask. A point on an occluder or outside the visible target is a miss regardless of the full target mask or its bounding box. The reference point is the visible mask pixel nearest its centroid; secondary error is Euclidean distance to that point in pixels, divided by the image diagonal sqrt(127²+127²). Mean and median error are reported (smaller is better). The identical point conventions for reference and predicted clean components explain exact zero distances in clean scenes when segmentation and selection are correct.

These are deterministic baselines on a fixed finite synthetic test set. Pointwise Wilson 95% intervals are provided as descriptive uncertainty for hit proportions; they are not multiple-comparison-corrected, and do not imply an independent sample from real-world image populations.

## Results

![Hit rates by condition](results/coverage.svg)

### Held-out test results

| Condition | Method | Hits / N | Hit rate | Wilson 95% range | Mean norm. error | Median norm. error |
|---|---|---:|---:|---:|---:|---:|
| overall | blind center | 64/450 | 14.22% | 11.30%–17.75% | 0.2416 | 0.2508 |
| overall | color only | 172/450 | 38.22% | 33.85%–42.79% | 0.2314 | 0.2400 |
| overall | color shape | 367/450 | 81.56% | 77.71%–84.87% | 0.0706 | 0.0000 |
| clean sparse | blind center | 18/90 | 20.00% | 13.04%–29.41% | 0.2237 | 0.2430 |
| clean sparse | color only | 44/90 | 48.89% | 38.82%–59.05% | 0.1878 | 0.2067 |
| clean sparse | color shape | 90/90 | 100.00% | 95.91%–100.00% | 0.0000 | 0.0000 |
| clean clutter | blind center | 12/90 | 13.33% | 7.79%–21.87% | 0.2400 | 0.2481 |
| clean clutter | color only | 42/90 | 46.67% | 36.71%–56.90% | 0.1917 | 0.2028 |
| clean clutter | color shape | 90/90 | 100.00% | 95.91%–100.00% | 0.0000 | 0.0000 |
| shifted clutter | blind center | 13/90 | 14.44% | 8.64%–23.16% | 0.2449 | 0.2516 |
| shifted clutter | color only | 38/90 | 42.22% | 32.54%–52.54% | 0.2295 | 0.2425 |
| shifted clutter | color shape | 51/90 | 56.67% | 46.36%–66.42% | 0.1655 | 0.0000 |
| occluded clutter | blind center | 11/90 | 12.22% | 6.96%–20.57% | 0.2519 | 0.2625 |
| occluded clutter | color only | 24/90 | 26.67% | 18.62%–36.62% | 0.2737 | 0.2832 |
| occluded clutter | color shape | 89/90 | 98.89% | 93.97%–99.80% | 0.0028 | 0.0000 |
| shifted occluded clutter | blind center | 10/90 | 11.11% | 6.15%–19.26% | 0.2477 | 0.2564 |
| shifted occluded clutter | color only | 24/90 | 26.67% | 18.62%–36.62% | 0.2741 | 0.2951 |
| shifted occluded clutter | color shape | 47/90 | 52.22% | 42.02%–62.24% | 0.1845 | 0.0056 |

### Analysis

1. **Compositional grounding matters.** Overall color-plus-shape hit rate was 81.56% (367/450) versus 38.22% (172/450) for color-only and 14.22% (64/450) for the blind center. The two image controls share the same deterministic color segmentation; the contrast illustrates the usefulness of shape discrimination when a color match alone is ambiguous.
2. **A clean-only benchmark would conceal the main failure.** In the two clean test conditions, color-plus-shape achieved 90/90 each. The held-out appearance-shift condition dropped to 51/90; adding occlusion dropped to 47/90. The generator jointly changes rotations, channel gains, illumination and noise, so this experiment does not isolate which factor causes each failure. The shape-stratified evidence is consistent with template sensitivity to rotation and appearance: under appearance shift, circle targets hit 29/30, squares 11/30, triangles 11/30; with appearance shift plus occlusion, circles 29/30, squares 12/30, triangles 6/30. That is a descriptive breakdown, not a causal ablation.
3. **Occlusion alone behaved differently.** Color-plus-shape still hit 89/90 under clean occlusion but color-only dropped to 24/90, consistent with a partially hidden target having fewer matching color pixels. Target median visible fractions were 67.8% for clean occlusion and 66.5% for combined shift+occlusion. Only one test image per image-based method triggered a no-component fallback (combined condition); most misses involved candidate discrimination rather than total absence of usable color components.
4. **Point error complements hit rates.** Color-plus-shape's mean normalized error was 0.0706 (about 12.7 pixels) versus 0.2416 (43.4 pixels) blind and 0.2314 (41.6 pixels) color-only. Its overall median normalized error was zero because many clean predictions exactly match the visible-mask centroid rule. This does not imply zero error for every condition.

The scene examples above take the first successful and first unsuccessful color-plus-shape scene by sorted ID where both exist; if no misses exist, the last scene is used as the second example. Green rings and magenta crosses are post-evaluation visualizations and never inputs to prediction. Full per-scene predictions, scores, per-condition results and shape/color class breakdowns are provided.

### Limitations and next experiments

This pilot isolates a narrow geometric and appearance setting. The rasterized shapes, known palette, grid layout, simple hard negatives, and neutral occluders differ sharply from real images. The structured reference does not test paraphrases, relational phrases, counting, multiobject references or unrestricted natural language. Target colors/shapes are seen at development; the held-out conditions test appearance and visibility shift only. Rotations, channel gains and noise are combined, not separately ablated. The baseline receives known color and shape prototypes, and has not learned perception or grounding. No learned model, human subjects, external datasets, real 3D environments or multimodal large model was evaluated. This is not a direct experiment on Molmo, ProcTHOR, Objaverse or any comparable system, and makes no claim of novelty.

Useful next steps are a factorial ablation separating rotation, color shifts and noise; an independently trained lightweight baseline with a predeclared training-only corpus; testing unseen compositions, varied prompt templates, overlapping distractors and textured backgrounds; and assessing performance on real, appropriately licensed and annotated data. Each requires a new protocol and held-out evaluation rather than tuning this test set.

## Reproduce

Tested locally in a Linux x86-64 cloud CPU environment using Python, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. The actual Python, platform and dependencies are in `results/metadata.json`. No paid APIs, external image downloads, private data or GPU are required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python grounding.py generate --split all
python grounding.py evaluate --split all
python audit.py
python make_examples.py
```

The generator uses NumPy PCG64 and SeedSequence keyed by master seed, split code, condition code, color/shape combination, and replicate. Fixed source, dependency versions and seed support deterministic generation; different dependency versions can lead to minor rasterization differences. `audit.py` checks all image hashes, split independence, balanced references, unique target combinations, hard distractors, mask integrity and independent recomputation of point metrics and summary values. `make_examples.py` regenerates the annotated example sheet and coverage SVG. All dataset imagery is original synthetic geometry.

## Dataset layout

Each `dataset/dev` and `dataset/test` directory contains RGB `images/`, binary `full_masks/` and `visible_masks/`, prompt-only `prompts.jsonl`, and a separate `annotations.jsonl` containing target masks, point, visible fraction, class/condition, image hash and object geometry. Coordinates are integer x,y pixels with origin at top left; arrays are indexed y,x. Ground-truth annotations are used only after prediction. `results/*_predictions.csv` contains coordinates and fallback flags without ground truth; `*_scores.csv` contains post-evaluation metrics; `*_summary.csv` and `class_breakdown.csv` contain condition/class aggregates.

## Validation and attribution

Eight unit tests cover scene determinism, split separation, prompt uniqueness and hard negatives, visible-mask and reference-point validity, metric behavior, actual shape-and-color prediction on a controlled test, center/fallback behavior and Wilson bounds. The source was frozen before held-out evaluation. The independent audit verified 558 images and 1,674 prediction records. The pilot was prepared with automated development assistance and has not undergone independent peer review.

## Follow-up: synthetic confidence calibration

[Retrospective probability calibration audit](confidence-calibration-audit/README.md) retains the original 576 development and 1,152 test queries and verifies all archived image/mask digests. A fixed mixed-dev margin-bin probability estimate reduces Brier from .1776 (constant) to .0513, but joint-condition calibration error is substantially higher; constructed prevalence weighting also exposes calibration sensitivity. Eight tests, exact independent aggregation of 90 summaries/900 bins, 3,000 paired cluster draws and byte-identical cloud replay passed. Descriptive synthetic diagnostics only, not natural-image performance or a new independent validation.

### Community-feedback replication: exact masks and rival sensitivity

[Independent replication of technical community feedback](community-rival-replication/README.md) credits Hugging Face Forums contributor [John6666](https://discuss.huggingface.co/t/feedback-requested-diagnosing-robustness-failures-in-synthetic-visual-pointing/194580/2), verifies 576 archived rendered images/1,338 candidate rows and exact-mask evidence, and reproduces the 120 conditioned circle-versus-triangle rival intervention. Exact same-color masks change 217/288 to 220/288 rotation+cut hits; 66/67 selection misses persist. In the paired square family, the unchanged ranker hits 19/120 with a circle versus 116/120 with a triangle, with 97 gains and zero losses, all exact target-pixel and outside-rival RGB controls passed. Seven checks, independent aggregate audit and exact Linux replay. Specific fictional shapes only; no general grounding, institutional affiliation or novelty claim.

### Learning exact synthetic silhouettes

[Occlusion augmentation diagnostic](silhouette-learning/README.md) uses 600 fresh training and 360 held-out base silhouettes with four paired conditions. Training with vertical truncation improves matched vertical classification from 171/360 to 355/360, but horizontal and diagonal gains are +9.17 and +5.00 percentage points. Exact normalized-mask overlap is disclosed; 4 focused and 32 original tests, exact Mac replay and unchanged original archive. Exact-mask classification only, not end-to-end visual grounding.

### Equal-budget augmentation diversity

[Directional augmentation transfer](silhouette-orientation-transfer/README.md) compares three equal-training-budget classifiers on 720 fresh training and 360 held-out bases. On four oblique directions not used in training, mixed-direction augmentation improves accuracy from 839/1,440 to 1,330/1,440 (+34.10 pp), while vertical-only accuracy drops 2.78 pp under diverse training. No exact normalized feature overlap on the primary oblique subset. Exact-mask classification diagnostic, four focused and 32 original tests, identical Mac replay.

### Strict image-level composition holdout

[Learned compositional candidate scoring](compositional-holdout/README.md), informed by John6666's technical feedback, excludes all six heldout pairs from every training image per fold. 864 train and 864 matched test images; marginal and additive methods hit 216/216 clean withheld targets and 131/216 shifted withheld targets, with no meaningful familiar-withheld gap in this controlled setting. Five focused and 32 original tests; independently audited 3,456 predictions, exact replay. Synthetic only, not a natural-image or novelty claim.
