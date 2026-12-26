# Partial-silhouette ranking under joint rotation and occlusion

**Independent fresh-seed synthetic visual-grounding experiment.** Motivated by the earlier observed combined rotation and occlusion failures, a fixed, deterministic part-aware template bank was compared against the original canonical and rotation-bank rankers. This is a targeted synthetic classical-vision method, not a learned model, new general-purpose algorithm, real-image evaluation or peer-reviewed study.

## Results

| Matched condition (288 scenes each) | Canonical | Rotation bank | Part-aware bank | Paired change vs rotation bank |
|---|---:|---:|---:|---:|
| Neither rotation nor occlusion | 280 | 280 | 280 | 0 pp |
| Rotation only | 179 | 280 | 268 | **−4.17 pp** |
| Occlusion only | 278 | 278 | 280 | +0.69 pp |
| Both rotation and occlusion (primary) | 183 | 219 | **280** | **+21.18 pp** |
| Overall (1,152 scenes) | 920 (79.86%) | 1,057 (91.75%) | 1,108 (96.18%) | **+4.43 pp** |

Under jointly rotated and occluded conditions the partial bank hit 280/288 (97.22%), versus 219/288 (76.04%) for the fixed rotation bank. It corrected 61 predictions with no paired losses in this primary condition. The descriptive layout-cluster 95% interval for that paired difference is +14.24 to +28.13 pp. In the combined cell, squares improved from 45/96 to 94/96, circles from 88/96 to 92/96, and triangles from 86/96 to 94/96.

The gain has a measurable trade-off: the rotation-only cell lost 12 hits and gained none. Overall, 64 gains and 13 losses yield +4.43 pp (descriptive interval +2.43 to +6.25). The overall triangle stratum actually lost one hit; improvement is not universal. Both methods retain identical color-component extraction and centroid-nearest pointing rules. Candidate-point oracle recall was 285/288 in the primary cell and 1,140/1,152 overall. We do not infer real-image recognition from that oracle.

## Method

The locally frozen [protocol](PROTOCOL.md) specifies a new seed, 72 independently generated base layouts, 18 known color-shape references, and 16 paired factorial conditions per layout (1,152 fresh scenes; 3,456 predictions). Source and original generator are pinned to [commit 8b7b806](https://github.com/iiankitsingh/procedural-visual-grounding-pilot/tree/8b7b806a65bd66d6b6437d4d956814ddf1b4ba73). We changed the seed and the scene ID prefix only, not the generator behavior. Images and geometry did not overlap with the prior factorial/oracle runs, and image hashes were checked against the original base pilot.

Each shape uses seven whole-shape rotation templates. The new bank provides 42 additional partial templates per shape: trim either the left or right of each rotated silhouette to approximate removal of 25%, 32.5%, or 40% of its pixels and then normalize in the original way. The fixed selection score is max(whole-template IoU, partial-template IoU minus 0.03); the penalty was set before evaluation. The method is applied blind to every RGB image and prompt, with no knowledge of ground-truth perturbation flags, masks, or annotations. This explicitly encodes the vertical strip mechanism from previous synthetic work, not arbitrary occlusion.

The initial condition-level paired contrasts and bootstrap method were fixed before evaluation. All predictions were saved and hashed before the scoring step opened labels. The bootstrap retains the entire base layout and resamples within each of the 18 references (four independent layouts per reference, 5,000 draws). The intervals are conditional descriptive results, not multiple-comparison-adjusted tests or estimates of natural-image accuracy.

## Reproduce

Tested on Linux CPU, CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0. No paid APIs, pretrained model, external images, GPU, private data or model weights needed.

```sh
git clone https://github.com/iiankitsingh/procedural-visual-grounding-pilot.git source
git -C source checkout 8b7b806a65bd66d6b6437d4d956814ddf1b4ba73
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 pillow==13.0.0
sha256sum -c FROZEN.sha256
python -m unittest -v
for stage in generate predict score summarize; do
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python experiment.py "$stage" --source source --output fresh_run
done
python audit.py --output fresh_run
```

The source generator, configuration and frozen canonical baseline are hash-verified before import. The compact result files include original prompts, annotations, digests, predictions and scores. Rasters can be regenerated rather than redistributed. Three focused unit tests passed; a separate audit verified all 1,152 image/visible-mask digests and all 3,456 predictions/hit values, base-layout completeness and summary counts. An independent fresh generation/prediction/scoring replay produced all result files byte-identically. Protocol and code were frozen locally before the test rather than externally registered. No claims of external validation, novelty, or ranking.

## Licensing and next question

See [LICENSE_SCOPE.md](LICENSE_SCOPE.md). Previous datasets and studies remain unchanged. These findings suggest a follow-up restricted to occlusion mechanisms not used in the template design and a controlled evaluation of whether the added template diversity introduces confusing matches under rotation alone. Do not tune on this test set.

Prepared with automated development assistance.
