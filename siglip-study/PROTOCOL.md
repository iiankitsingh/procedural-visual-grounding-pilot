# Frozen-region visual-language ranking experiment

Question: can a real pretrained image-text encoder rank fixed candidate regions to ground structured color+shape references on an existing synthetic benchmark? Contrast region ranking with point proposal recall, and diagnose color/shape binding failures under distribution shift. This is a zero-shot frozen-encoder analysis, not a frontier VLM evaluation or a new dataset.

## Model and provenance

Google SigLIP base (patch16, 224px), official organization repository `google/siglip-base-patch16-224`, revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`, public Apache-2.0 card. Official 812,672,320-byte safetensors SHA256 `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`. Only pinned safetensors and tokenizer/config files are downloaded; no pickle, remote code, external inference, credentials or paid compute. Sources: https://huggingface.co/google/siglip-base-patch16-224 and https://arxiv.org/abs/2303.15343. Original research repository: https://github.com/google-research/big_vision.

## Frozen benchmark and evaluation subset

Input is the existing `iiankitsingh/procedural-visual-grounding-pilot` v1 artifact (original commit `ad00315c30374b00cf8252d1f24bff7e251e626f`), whose dataset and annotations are public. Use test prompt-manifest IDs ending in replicate `-00` or `-01` only: 2 repetitions × 18 target combinations × 5 conditions = 180 scenes, 36 scenes in each condition. Selection uses only identifiers, not images, labels, original prediction correctness or model scores. The benchmark has already been analyzed with classical baselines; this is a new zero-shot method evaluation on a frozen synthetic split, not an untouched or secret test set, and does not establish external generalization. No training, coefficient fitting, prompt search, or test-adaptive thresholding. Development may be used only for an entrypoint smoke test, not optimizing predictions. Run held-out scoring once with fixed protocol, with a same-config deterministic replay if practical.

## Matched region proposals

All methods rank the same 9 fixed image crops: an equal-ish 3×3 pixel grid over 128×128, boundaries [0,43,85,128]. This known layout prior is deliberate and makes the task candidate ranking rather than generic object detection. Every cell gets one image-derived candidate point: compute chromaticity nearest-palette segmentation using the frozen benchmark's palette and thresholds; select the largest 8-connected single-color component of at least 25 pixels within the cell, and take its pixel nearest its centroid. If none exists use the cell center. Neither target color nor shape enters candidate generation. Candidate coordinates and region content depend only on RGB input; ground truth is never passed to the inference functions. Crop pixels are raw RGB, resized by official SigLIP processor to 224×224. The geometry of the original dataset guarantees each object's center lies in one cell; the scoring code uses annotations afterward to identify selected cells and point recall.

## Fixed ranking conditions

All methods predict the shared candidate point of their selected cell. Ties resolve by row-major cell index. Compare:
- Joint pretrained ranking: maximum cosine similarity between normalized SigLIP image embedding per crop and the text embedding of `a {color} {shape}`. Exactly one template; no prompt ensemble.
- Color-text-only ablation: same pretrained image crops ranked by `a {color} shape`.
- Shape-text-only ablation: same crops ranked by `a {shape}`.
- Matched classical ranking: prioritize candidate components whose estimated nearest-palette color matches target, then normalized silhouette IoU against frozen canonical target template. No candidate component ranks below an existing component.
- Image-only ranking control: choose largest candidate component, independent of prompt.
- Text-only ranking control: SHA256 of the structured prompt mapped modulo 9, independent of image; final point still uses shared image proposals, so this is a text-only *ranking* control, not a pure no-image pointer.
- Blind center: fixed image-center point, separately reported; no rank selection.

All text embeddings are cached for the fixed 18 joint prompt combinations, 6 color-only and 3 shape-only strings. No task labels, ground truth, candidate annotations, or previous model outcomes may enter scoring until every prediction and candidate record is persistently saved.

## Metrics

Use original frozen `point_metrics` and Wilson intervals. Primary: visible-mask point hit rate. Secondary: mean normalized Euclidean distance to visible target reference point. Decompose into any-candidate visible point recall, selected target-cell accuracy, conditional correct target-cell selection given any-candidate visible-point recall, and point hit when target cell is selected. Classify each selected cell from its annotated object center into correct binding, color correct/shape wrong, shape correct/color wrong, both wrong, empty cell. Blind center has no cell-ranking binding classification. Report all five conditions and overall, denominators, Wilson 95% descriptive intervals and raw scores. No statistical significance claims or external benchmark parity; cell proposals, class vocabulary, synthetic textures and hand-designed prompt format strongly limit scope.

## Runtime-only amendment before observing any holdout scores

The initial 180-scene attempt reached 10 encoded scenes at 83 seconds with the three-thread CPU cap. At approximately 6.85 seconds per scene after initialization, the projected runtime exceeded the 900-second hard wall cap. It was interrupted before the program wrote any prediction, candidate, score or summary file. Only the progress log and running-status metadata were observed; no held-out similarity scores, predictions, hit rates or errors were read. The attempt's original frozen manifest is retained, along with the aborted metadata/progress log.

To preserve the time/CPU bound while retaining all 18 target combinations, all five conditions, and balanced color/shape marginals, the final predeclared run uses 120 scenes: for each condition, replicate 00 of every 18 color/shape combinations plus replicate 01 for exactly six combination indices {0,4,8,9,13,17}, chosen by color-index*3 + (color-index modulo 3). This yields 24 scenes per condition, 4 per color and 8 per shape within every condition. This deterministic amendment depends only on runtime and manifest IDs, not predictions, images, labels, or observed performance. All methods, thresholds, candidate generation, model weights, prompts and metrics are unchanged. The final holdout remains 100–450 scenes as scoped. A new frozen source/protocol checksum is recorded before the final run.
