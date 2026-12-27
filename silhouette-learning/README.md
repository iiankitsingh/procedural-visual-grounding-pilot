# Learning synthetic silhouettes: augmentation transfers unevenly across cut orientations

This original exact-mask diagnostic follows the [community-feedback replication](../community-rival-replication/) and [occluder geometry generalization](../occluder-geometry-generalization/) studies. Does training a simple shape classifier on one type of occlusion improve classification when the cut direction changes? No RGB image model, language grounding, external images or real-world deployment was tested. Prepared with automated development assistance; not peer reviewed.

## Prespecified experiment

[Protocol](PROTOCOL.md) and source were frozen before test generation. Fresh synthetic circle, square and triangle masks come from the original rasterizer, with independently seeded randomized positions, sizes and rotations. 600 training and 360 test base masks (balanced by class) have no shared exact full-mask SHA256 identities. Exact visible masks are supplied as classifier inputs, cropped to their own bounding boxes and resized to 32x32 as in the original template comparator. There is no knowledge of the concealed shape pixels at prediction. Training clean-only and vertical-cut-augmented multinomial logistic regression models use the same 600 base masks, equal 1,200 training examples (clean duplicated versus clean once plus one vertical cut), fixed settings, and no test tuning. Training-only convergence amendment increased iteration capacity before any test masks were generated; both fits converged.

## Results: 360 held-out bases, four paired conditions

| Condition | Fixed canonical template classifier | Clean-only logistic classifier | Vertical-augmented logistic classifier | Paired change (percentage points) | Descriptive stratified 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Clean | 162/360 | 360/360 | 360/360 | 0.00 | 0.00 to 0.00 |
| Vertical cut | 35/360 | 171/360 | 355/360 | +51.11 | +47.50 to +54.72 |
| Horizontal cut | 78/360 | 162/360 | 195/360 | +9.17 | +6.39 to +11.94 |
| Diagonal cut | 160/360 | 169/360 | 187/360 | +5.00 | +0.83 to +9.17 |

The primary vertical-cut comparison improves from 47.50% to 98.61% (185 gains, 1 loss). Horizontal and diagonal cuts improve less, from 45.00% to 54.17% and 46.94% to 51.94%, respectively. In particular the diagonal result contains 31 regressions and 49 gains. High vertical robustness does not transfer broadly, even with perfectly segmented visible masks. Cut severity spans approximately 22–43% removed across the test; the canonical comparator is fixed orientation, not the later rotation-bank ranker or a trained model.

The bootstrap resamples complete base masks within each shape stratum. Its intervals describe paired outcome variation within this deliberately balanced synthetic design, not population or real-world confidence. The four conditions share bases and are **not** 1,440 independent observations.

### Exact normalized masks are not all novel

Bounding-box normalization collapses translations and some radius/rotation differences. While no original full-mask identities repeat across train/test, 200/360 clean and 110/360 vertical test normalized masks exactly match a training normalized mask (union of both training regimes). There are 7/360 horizontal and no diagonal overlaps. As an exploratory check restricted to normalized inputs absent from *both* regimes, the clean/augmented counts are 160/160 vs 160/160 clean, 154/250 vs 245/250 vertical, 155/353 vs 188/353 horizontal, and 169/360 vs 187/360 diagonal. This is not a new confirmatory subgroup or evidence of novel semantic categories.

## Reproducibility

Run from the repo root using Python 3.12:
```sh
python -m pip install -r silhouette-learning/requirements.txt
python silhouette-learning/study.py ./silhouette-replay
(cd silhouette-learning && python -m unittest -v test_study)
```
The output path must be new. The archived [predictions](results/predictions.csv), [summary](results/summary.csv), [confusion tables](results/confusion.csv), and [metadata](results/metadata.json) were byte-identical across two independent invocations on Apple Silicon. Python 3.12.15, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, scikit-learn 1.8.0. Four extension tests and 32 original root tests passed, the original independent audit verified 558 images and 1,674 reference predictions, and all 1,697 historical artifact identities were preserved. Source/protocol freeze is recorded in FROZEN_BEFORE_RUN.sha256. The first training-only attempt aborted on nonconvergence as designed; PRE_CONVERGENCE_AMENDMENT.sha256 records its hashes.

The synthetic masks are generated on demand, not released as a new dataset. The repo's existing license scope applies unchanged. This is an educational classification diagnostic with only three shapes, a known rasterizer, no segmentation, clutter, candidate selection, natural images, semantic references or pointing task. It does not establish that a grounder can improve by these amounts or that directional augmentation works for other occlusion geometries.
