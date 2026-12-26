# Where visual pointing fails: a preregistered-style oracle decomposition

**Fresh-seed replication and diagnostic analysis of the synthetic visual-grounding pilot.** Prepared for Ankit Singh with automated development assistance. This work refines the published factorial extension, rather than introducing a new grounding model. It is an original, CPU-only classical-vision investigation, not peer-reviewed research or evidence about frontier visual-language models, robotics, or real photographs.

## Research question and source

The previous [paired factorial study](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/tree/7afd32eb2c4f8cea42fe5b39161c9f639b361e1d/factorial-extension) found that changing the fixed canonical shape template to a bank of seven rotations improved hit rate by 14.24 percentage points. But the candidate-point diagnostic did not separate whether the target was extracted at all from whether the component's chosen point was viable. Nor did the aggregate resolve the interaction between rotation and occlusion.

Diagnostic datasets such as [CLEVR](https://arxiv.org/abs/1612.06890) (Johnson et al., 2017) motivate isolating abilities rather than reporting only aggregate accuracy. [PointArena](https://arxiv.org/abs/2505.09990) (Cheng et al., 2025) provides a much broader language-guided pointing evaluation. This tiny, analytically controlled synthetic study does not evaluate those systems or their data, nor is its percentage comparable to either benchmark.

The [protocol](PROTOCOL.md) and initial source manifest were fixed locally before evaluating this fresh seed; this is not an externally timestamped or registered preregistration. The first freeze and correction to an audit accessor are retained in `pre-audit/` (see [audit note](AUDIT_NOTE.md)). The source in `source/` is pinned to public commit 7afd32eb2c4f8cea42fe5b39161c9f639b361e1d. The analysis reuses exact original generator and baseline code; only the in-memory sampling seed changes from 2026122701 to 2026122703. New scene names and data are independent of both prior v1 and factorial images.

## Design and oracle hierarchy

There are 72 fresh base layouts (four per each of 18 known color-shape references), each rendered under 16 matched rotation × photometric × noise × occlusion conditions (1,152 scenes). The two unchanged methods share segmentation and component-to-point rules; only the shape score differs. No training, threshold tuning or test-time inspection of labels occurs during prediction. Predictions are produced from RGB and prompt in a separate program invocation, then checksummed before the scoring invocation accesses masks. The vocabulary and known color–shape combinations are reused intentionally: this is an independent layout replication, not a compositional holdout or generalization to new semantic classes.

Given extracted components and the ground-truth visible target mask:

1. **Actual:** did the fixed selected point hit?
2. **Ranking oracle:** could any extracted component's frozen centroid-nearest point hit?
3. **Point oracle:** does any extracted component overlap at least one visible target pixel, allowing an oracle to choose an arbitrary intersecting pixel?
4. **Mask oracle:** does the true visible mask contain a point? Always yes by construction.

The no-component center fallback is retained at every oracle level if it hits. We verify the nested inequalities for every scene, and attribute each failure to the first relevant gap: **ranking** (step 2 minus 1), **point representation** (step 3 minus 2), or **extraction** (step 4 minus 3). These intentionally optimistic, label-dependent, non-deployable oracle ceilings are not interchangeable with model performance. A one-pixel overlap is sufficient for the third ceiling; the continuous coverage and IoU columns provide additional evidence. The word "ranking" describes a candidate selection failure under the frozen scorer, not a claim about semantic reasoning or an exclusive causal mechanism in real-world systems.

Candidate-level records retain pixel area, point, target overlap and IoU, canonical and bank silhouette IoU scores, and each method's rank. Scoring reconstructs both candidate rankings and checks that their first-ranked component points exactly match the immutable predictions. For rank failures it records the best viable candidate's rank, score and the gap to the selected candidate. Rank loss can occur through inferior shape score, size tie-break or stable ordering; no arbitrary near-tie tolerance is used.

## Results

![Oracle decomposition and rotation–occlusion interaction](results/oracle_diagnostics.svg)

| Fixed method | Hits | Ranking misses | Point-representation misses | Extraction misses |
|---|---:|---:|---:|---:|
| v1 canonical | 870 (75.52%) | 266 (23.09%) | 8 (0.69%) | 8 (0.69%) |
| Rotation-bank | 1,065 (92.45%) | 71 (6.16%) | 8 (0.69%) | 8 (0.69%) |

The absolute paired improvement is **16.93 pp** (descriptive base-cluster 95% interval +14.32 to +19.53). Every increase in hit rate is accounted for by a decrease in ranking failures under this exact decomposition, as expected from the shared extraction/point rules. Both methods have a ranking-oracle ceiling of 1,136/1,152 (98.61%), target-overlap oracle ceiling of 1,144/1,152 (99.31%), and mechanically perfect mask oracle. The average union coverage of visible-target pixels is 98.40%. All eight extraction failures had no components at all; the remaining eight failures reflect nonempty overlap but no candidate point on the target. Conditional on viable candidate-point availability, actual hits were 76.58% and 93.75%. All observed ranking failures involved a strictly lower template-shape score for the best viable candidate relative to the selected candidate; none was resolved by the existing size or stable-order tie-break.

### Interaction: the bank still ranks occluded rotated shapes poorly

| Rotation / occlusion | v1 hits /288 | Bank hits /288 | Bank ranking misses |
|---|---:|---:|---:|
| Neither | 283 | 283 | 1 |
| Occlusion only | 279 | 281 | 3 |
| Rotation only | 160 | 284 | 0 |
| Both | 148 | 217 | 67 |

Each cell marginalizes equally over photometric and noise variants. The bank repairs most rotation-only failures but has **67/288 ranking misses under combined rotation and occlusion**, despite the same oracle point availability (284/288) in all four cells. The rotation–occlusion hit-rate difference-in-differences is −22.57 pp for bank [−28.82, −16.67], mirrored exactly by +22.57 pp ranking-failure interaction [16.67,28.82]. The point-representation and extraction interactions equal zero in this replication, not evidence that such effects are universally absent. V1's interaction is −2.78 pp [−8.33, +2.78]. Thus partial-shape-aware ranking is a more directly evidenced next experiment than changing the segmentation threshold in these fixtures; no improvement from an unimplemented method is claimed.

Descriptive percentile intervals resample whole base-layout IDs within each reference (2,000 bootstrap draws, seed 2026122704), retaining within-layout paired conditions and method outputs. Each reference has only four base layouts, and these intervals are not multiplicity-adjusted tests or estimates for natural images.

## Reproduce and inspect

From this directory using Linux CPU, CPython 3.12.16 with NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r source/requirements.txt
sh run.sh
```

The runner verifies the source and new freeze manifests, executes five unit tests, generates fresh RGB/mask files in a local `work/` folder, calls the unchanged predictors without annotations, freezes predictions, scores all candidates, computes group summaries and runs an independently reconstructed hierarchy/rank/summary audit. All raw manifest, prediction, candidate, per-scene scoring and interval outputs are included in `results/`. The bulky generated rasters are not bundled. The original source's own runner and tests are retained for hash provenance, but the entrypoint for this extension is the root `run.sh`. The published previous study's image/geometry digests and original v1 digest manifest are included so the fresh-image separation check does not rely on network access.

The audit checked 72 unique layout geometries, 1,152 distinct fresh image digests, zero image overlap with the prior 558 v1 and 1,728 factorial images, zero prior-factorial geometry overlap, 2,304 prediction rows, 2,676 component rows, exact candidate ranking and prediction agreement, and telescoping oracle counts. See `results/audit.json`. This code and data were not published or independently reviewed by external researchers at preparation time.

## Limitations and next step

The generator uses a small known color palette, simple polygons, constrained layout geometry, target-only strip occlusion and fixed ranges. The observed segmentation ceiling will not generalize to cluttered photographs, soft/irregular masks, ambiguous referring expressions or multiple matching objects. Oracle labels are privileged information and cannot be supplied to deployable methods. The rank analysis confirms that shape scores misorder viable candidates; it cannot infer a unique perceptual cause merely from score margins. Neither the original study nor this replication is trained on compositional splits, so there is no evidence about unseen color–shape combinations or learned transfer. A genuinely new compositional experiment would require excluding held-out combinations from any fitting/tuning and controlling distractor appearances, not simply renaming known templates. A meaningful next test would preregister an occlusion-aware shape similarity measure and evaluate on another fresh seed plus varied occluder locations, with the same fixed baselines and oracle decomposition.

This extension is now published with the owner’s approval. Original code is MIT-licensed and original synthetic data and annotations are CC BY 4.0; see [LICENSE_SCOPE.md](LICENSE_SCOPE.md). Copied public source retains its existing licenses. No external review or preregistration is claimed. Prepared with automated development assistance.
