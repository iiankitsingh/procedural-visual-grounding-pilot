# When should a visual pointer abstain?

A controlled extension of the [Procedural Visual Grounding Pilot](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/tree/e1fa2c3148d6c1f6413e0239668f3bab61d836b5). Previous pointing benchmarks assumed that the requested target existed. A useful evaluation also needs cases where the requested color-and-shape combination is absent.

## Main result

A frozen classical rotation-bank pointer, with a threshold fitted exclusively on the development set, substantially reduced pointing at nonexistent targets. On 1,152 held-out matched synthetic queries, a simple development-calibrated IoU rule reduced false acceptances from **852/864 (98.61%) to 9/864 (1.04%)**, while correctly pointing to **207/288 (71.88%)** present targets rather than 265/288 (92.01%). Balanced utility increased from 46.70% to 85.42% (**+38.72 percentage points**, descriptive paired layout-bootstrap 95% interval +36.98 to +40.34 pp). This trade-off supports the pre-specified hypothesis: rejection helps when the target does not exist, but it sacrifices valid predictions.

A competing evidence margin, also fitted only on development, reported 250/288 correct present targets and 64/864 false accepts; balanced utility was 89.70%. This is a secondary prespecified comparator, not a test-tuned replacement for the primary IoU rule.

| Decision rule | Correct accepted, present (288) | Wrong accepted, present | Abstained, present | False accepted, absent (864) | Balanced utility |
|---|---:|---:|---:|---:|---:|
| Always point | 266 | 22 | 0 | 864 | 46.18% |
| Require component | 265 | 19 | 4 | 852 | 46.70% |
| IoU, all-condition dev | 207 | 0 | 81 | 9 | 85.42% |
| Margin, all-condition dev | 250 | 2 | 36 | 64 | 89.70% |
| IoU, clean-only dev | 152 | 0 | 136 | 0 | 76.39% |
| Margin, clean-only dev | 197 | 0 | 91 | 1 | 84.14% |

![Actual held-out correct pointing and false acceptance rates](results/tradeoff.svg)

- The primary threshold accepts 216/1152 (18.75%) overall queries, 207 of which are correct (95.83% accepted correctness at the fixed 1:3 present/absent mix). This is not a prevalence-independent precision estimate.
- The critical limitation is joint rotation, appearance shift and occlusion: only 16/72 present targets correctly accepted and 8/216 absent targets falsely accepted. In clean conditions the same primary threshold rejects all 216 absent queries and accepts all 72 true targets correctly. Calibration does not remove the generalization gap.
- Across all conditions, all nine primary false accepts occur in the same-color wrong-shape replacement group; no false acceptance occurs in the removed-target or wrong-color groups. These are matched synthetic counterfactuals, not natural-language hallucination scores.

## Design

The local protocol and experiment source were frozen by hash before prediction or scoring; hypotheses and thresholds were fixed in advance except for development-only threshold fitting. The reference combination is identical across the four variants of each layout/condition; only the original target cell changes. Eight original objects include a same-color different-shape distractor and a same-shape different-color distractor. Neutral occlusion and photo/noise streams are shared across siblings. The predictor receives only RGB and prompt and never variant labels or masks. Raw predictions were sealed before scoring; threshold values were chosen on development only and SHA-sealed before test outcomes were read.

- 36 development and 72 held-out layouts, balanced across 18 requested references.
- 4 appearance conditions × 4 present/absent variants = 576 development + 1,152 held-out images.
- 1,728 fresh image digests, no overlap with 5,598 prior known image digests; no shared layout digest between development and test.
- Existing color components, geometric rasterization and fixed seven-angle rotation-bank scoring are used unchanged. The IoU rule and contrastive shape-margin rule add simple decision thresholds. This is not a learned confidence model, probability calibration or claim of novelty.
- Primary paired difference uses 3,000 layout-cluster bootstrap draws stratified by reference; all sixteen sibling conditions/queries remain grouped. This percentile interval is descriptive conditional uncertainty on the chosen procedural task.

## Reproduce

From a separate clone of the pinned repository, using Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0:

```sh
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git /tmp/abstention-source
git -C /tmp/abstention-source checkout e1fa2c3148d6c1f6413e0239668f3bab61d836b5
python -m venv /tmp/abstention-venv
. /tmp/abstention-venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ABSTENTION_SOURCE=/tmp/abstention-source
sha256sum -c FROZEN.sha256
python -B -m unittest -q
for stage in generate predict calibrate summarize; do
  python -B experiment.py "$stage" --source "$ABSTENTION_SOURCE" --work /tmp/abstention-work --out /tmp/abstention-results
done
python -B audit.py --source "$ABSTENTION_SOURCE" --work /tmp/abstention-work --out /tmp/abstention-results
python make_figure.py /tmp/abstention-results
diff -qr results /tmp/abstention-results
sha256sum -c ARTIFACTS.sha256
```

Four tests passed. Two complete runs produced byte-identical compact artifacts (including the chart). The independent audit of each replay verified 1,728 scene/mask digests, prompt and absence labels, disjointness, matched counterfactual invariants, development-only exact optimum, 6,912 decisions, all 30 summary and 90 negative-type counts, and 3,000 bootstrap draws. The study distributes compact annotations, prompts, prediction and score summaries instead of rendered rasters. No paid model, external imagery, credentials or private data was used. Existing source code license is preserved; no new separate data license grant is made.

## Limitations

Synthetic closed-vocabulary shapes/colors, simple matched geometry, controlled neutral occlusion, one fixed reference mix and development/test generator family. The original fixed visual pointer has no learned language capabilities. The thresholds have not been validated on natural images, open-world prompts, unseen categories, realistic occlusion, a language model, or other class prevalences. Do not tune on these held-out results or claim external endorsement, affiliation, novelty, or human peer review.
