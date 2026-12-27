# Strict image-level composition holdout: learned candidate scoring

An independent synthetic experiment by Ankit Singh, inspired by [John6666's public technical feedback](https://discuss.huggingface.co/t/feedback-requested-diagnosing-robustness-failures-in-synthetic-visual-pointing/194580/2) about withholding pairs from every development image, not only its prompt. This is not peer reviewed or a research collaboration claim.

## Design

The [pre-computation protocol](PROTOCOL.md) defines three folds. Each holds out six of the 18 color–shape pairs, while every color and shape remains familiar individually. The withheld pairs never occur as training targets **or distractors** within that fold. The 864 generated training and 864 test images have distinct RGB digests. The test images form 216 paired layouts, each with familiar/heldout versions and two appearances. Recoloring the target and same-color rival changes the pair identity but preserves geometry, target mask, noise draw, all outside pixels and the rival's shape. All other test objects are familiar. The original geometry and palette are deliberately known synthetic-domain conventions.

All learned scorers train on the same extracted candidate features: mean RGB chromaticity, normalized 32×32 silhouette. Marginal nearest-centroid separately learns color and shape prototypes; additive least-squares learns a joint feature centroid as the sum of color and shape coefficients. An observed-pair centroid control cannot score an unseen label and explicitly abstains; it is a structural coverage control, not a fair unrestricted zero-shot model. The frozen classical baseline uses its known palette and original shape templates. Prediction functions receive only RGB and the requested pair; the target mask is used for labels at training and for scoring, not for test selection. No occlusion or new language variants are evaluated.

## Results

Hits out of 216 matched layouts in each appearance and target group.

| Method | Clean familiar | Clean withheld | Shifted familiar | Shifted withheld |
|---|---:|---:|---:|---:|
| Marginal prototypes | 216 | 216 | 131 | 131 |
| Additive prototypes | 216 | 216 | 130 | 131 |
| Classical fixed baseline | 216 | 216 | 120 | 120 |
| Observed-joint coverage control | 216 | abstains 216 | 131 | abstains 216 |

The factorized and additive learned methods find every clean target, despite the image-level holdout. Their shifted hit rates fall to about 61%, but withheld pairs do not suffer disproportionately in this controlled sample. Marginal and classical predictions have no paired correctness switches; additive has one heldout-only gain and zero familiar-only gains (heldout minus familiar +0.46 percentage points, descriptive paired bootstrap 95% percentile interval [0, 1.39]). The candidate oracle has a viable target point in all 864 test images, including all shifted images. Available target points therefore do not guarantee the correct candidate will rank first.

This is a negative result for the hypothesized composition penalty in this specific setting: the paired geometry is highly controlled, and the disjoint attributes, segmentation and feature representation strongly favor compositional scoring. Perfect clean accuracy is not proof of generalized reasoning or learned natural-image transfer. The shifted conditions primarily combine rotation with modest color gain and noise; the experiment does not identify the individual effect of each. The repeated paired conditions and structured folds are not independent natural-image samples. The percentile intervals describe the fixed synthetic layout strata only. No comparison to a trained large vision-language system, no claim of novelty, no external validation of these new results. Exact normalized feature overlap is not ruled out by unique RGB hashes.

## Replay and audit

Tested using Python 3.12.15, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, macOS arm64 CPU, one BLAS thread. From repository root:

```sh
shasum -a 256 -c compositional-holdout/PROTOCOL.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B compositional-holdout/study.py --out fresh-compositional-results
python -B compositional-holdout/audit.py --out fresh-compositional-results
diff -qr compositional-holdout/results fresh-compositional-results
(cd compositional-holdout && python -B -m unittest -v)
python -B -m unittest -v
python -B audit.py
python -B verify_frozen_artifacts.py
```

Five focused tests and 32 original tests passed; the original standalone scorer replay and 1,696 frozen current artifacts plus historical README passed. The independent audit regenerated 1,728 unique RGB byte hashes, verified 432 matched condition/layout pairs including all outside-rival pixel and target-mask checks, independently computed 3,456 prediction hits and eight paired summaries (including bootstrap intervals); all four new CSVs reproduced byte-for-byte. The audit uses the shared deterministic renderer, not an independent renderer implementation. See [inventory](results/inventory.csv), [predictions](results/predictions.csv), [scores](results/scores.csv), [summary](results/summary.csv). Only original code and derived results are provided; raw images are regenerated on demand. Existing repository license and attribution apply, no new data license grant. Automated development assistance used.
