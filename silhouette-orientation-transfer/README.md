# Equal-budget directional augmentation: transfer to untrained oblique cuts

Following the [learned-silhouette pilot](../silhouette-learning/README.md), this controlled study asks whether training on several occluder orientations, instead of only vertical cuts, improves classification of unseen directions at the same training budget. Original synthetic exact visible masks only; no end-to-end visual grounding or external imagery. Prepared with automated development assistance; not peer reviewed.

[Protocol](PROTOCOL.md) and study code were fixed before test generation. Train on 720 new full masks, test on 360 new full masks, rejecting exact full-mask hash overlap with each other and all 960 earlier full masks. Each model receives 1,440 training records: duplicate clean, clean plus vertical, or clean plus one of four balanced vertical/horizontal/diagonal directions per base. This keeps training data count, shape, the desired occlusion severity and logistic regression settings fixed. The diverse direction schedule has exactly 60 cases per shape and direction. The test contains clean, four training orientations and four held-out oblique projection directions, paired by base mask, with the same sign and desired removed fraction across directions on each layout.

| Test subset | Clean-only correct | Vertical-only correct | Diverse correct | Diverse minus vertical (pp) |
|---|---:|---:|---:|---:|
| Four untrained oblique directions (1,440) | 1,010 | 839 | 1,330 | +34.10 |
| Four training directions (1,440) | 669 | 907 | 1,369 | +32.08 |
| Clean (360) | 360 | 360 | 360 | 0.00 |
| Vertical (360) | 177 | 353 | 343 | -2.78 |
| Horizontal (360) | 165 | 193 | 344 | +41.94 |
| Positive diagonal (360) | 165 | 182 | 343 | +44.72 |
| Negative diagonal (360) | 162 | 179 | 339 | +44.44 |

Primary comparison: **58.26% to 92.36%** on four held-out oblique directions; 34.10 pp (descriptive paired layout-bootstrap interval 32.01 to 36.18 pp, 518 gains and 27 losses). The clean-only model scored 70.14% on oblique cuts; the vertical-specialized classifier is worse than clean-only there. The diverse model gives up 10 vertical-only successes under the matched vertical cut. Diversity at equal budget therefore improves this deliberately limited transfer test, with a specialization trade-off. No normalized test silhouette in the four oblique conditions exactly matched the union of training normalized silhouettes, unlike clean (215/360) and trained-direction cuts (281/1,440). This rules out exact feature repeats in the primary comparison, not related shape families or semantic overlap. No counts are independent across cut variants: the primary 1,440 rows represent 360 distinct bases. Bootstrap resampling preserves entire layouts and shape strata.

See complete [predictions](results/predictions.csv), [summary](results/summary.csv), [class breakdown](results/class_breakdown.csv), and [metadata](results/metadata.json). No new dataset license grant; masks generated on demand.

## Reproducibility

Use Python 3.12 and the pinned requirements in the preceding study. From the repository root:

```sh
python -m pip install -r silhouette-learning/requirements.txt
python silhouette-orientation-transfer/transfer.py ./orientation-replay
(cd silhouette-orientation-transfer && python -m unittest -v test_transfer)
```

The new output directory must not already exist. Two runs produced byte-identical outputs with Python 3.12.15, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0 and scikit-learn 1.8.0 on Apple Silicon M1. All three fits converged, 4 focused and 32 original root tests passed; the baseline audit verified 558 original images and 1,674 predictions, the original artifact identities and freeze checks passed. The results are restricted to simple synthetic exact visible shapes, three known classes, known binary silhouette input and a small linear classifier, not image segmentation, point selection, real-world reasoning or use of general image models.
