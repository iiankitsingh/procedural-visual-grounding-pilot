# External prediction evaluation (schema v1)

The benchmark originally shipped with fixed classical baselines and their evaluation. This optional interface lets a separate model or algorithm produce integer point predictions and score them against the same frozen dataset without modifying the original experiment. It is not a hosted leaderboard or a hidden test set: image annotations and masks are intentionally public for reproducibility. A valid file demonstrates schema and scoring correctness, not that predictions were produced independently.

## 1. Set up

Use Python 3.12 and the original pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

## 2. Generate an input template

```bash
python score_submission.py template --split test --output submissions/my-method.csv
```

The CSV is generated using only `dataset/test/prompts.jsonl` and contains the exact 450 required scene IDs with blank coordinate fields. The development split is available with `--split dev` and has 108 required IDs. Use the selected split's prompt manifest to locate the RGB image and reference text. For a genuinely independent evaluation, run your predictor on these images and prompts only; do not inspect masks, target points, annotations, or prior predictions to construct a claimed independent result. The scorer itself reads annotations only after validating the entire submission against prompt-only IDs.

Fill each row with a prediction. The coordinates are pixel integers in the **original 128 × 128 image**, with origin at top left, x increasing rightward, y increasing downward, and inclusive bounds 0–127. If your method uses resized images or normalized coordinates, convert them back to the original integer-pixel space before submission. There is no implicit coercion, clipping or coordinate normalization.

### CSV

Header and field order must be exactly:

```csv
scene_id,pred_x,pred_y
test-01-00-00,64,63
```

This one-row example only illustrates the schema; it is not a valid complete test submission.

### JSON Lines

To use JSONL, generate the template with a `.jsonl` output path. Each line must be an object with exactly three fields:

```json
{"scene_id":"test-01-00-00","pred_x":64,"pred_y":63}
```

A JSON template uses null values until filled. CSV templates use empty values. Both are deliberately rejected as incomplete submissions. JSON coordinates must be integers, not booleans, strings or floats. CSV coordinates must contain decimal digits only. Duplicate JSON keys, extra fields, missing IDs, duplicate IDs, unexpected/cross-split IDs, missing values, nonintegral coordinates and out-of-bounds coordinates are rejected. Input order is arbitrary; scores are emitted in canonical prompt-manifest order.

## 3. Score

```bash
python score_submission.py score \
  --split test \
  --predictions submissions/my-method.csv \
  --output submissions/my-method-report
```

Output must be a new path outside the benchmark dataset and original `results/` directory. Existing files/directories are not overwritten. Invalid files return exit code 2 and do not create an evaluation report.

The scorer produces:

- `scores.csv`: per-scene point hit against the **visible** target mask, pixel distance to the visible reference point, distance normalized by image diagonal, and condition/class labels.
- `summary.csv`: overall and per-condition counts, hit proportions, pointwise descriptive 95% Wilson ranges, mean and median normalized error, and median visible fraction.
- `class_breakdown.csv`: color and shape strata within each condition and overall, with the same metrics and Wilson ranges.
- `metadata.json`: schema version, split, number of scenes, exact submission and prompt-manifest SHA256 digests, coordinate convention and metric definitions. Additional reproducibility fields fingerprint the scoring references.

### Reference-input fingerprints

The scorer captures the exact prompt and annotation manifest bytes and visible-mask image bytes it actually reads. Metadata includes `annotation_manifest_sha256`, `visible_masks_sha256`, `visible_mask_count`, `scoring_reference_sha256` and `scoring_reference_digest_version` (currently 1). The mask digest is SHA-256 of the compact ASCII JSON array of objects `{"scene_id": "...", "sha256": "..."}` in canonical prompt-manifest order; each inner SHA-256 is of the original encoded visible-mask bytes. JSON serialization uses sorted keys, `ensure_ascii=True`, separators `(",", ":")` and no trailing newline. The reference digest uses the same serialization convention over the object with fields `split`, `prompt_manifest_sha256`, `annotation_manifest_sha256`, `visible_masks_sha256`, and `visible_mask_count`.

The reference fingerprint is independent of prediction row order, prediction values and output location; it distinguishes scoring-reference snapshots that have identical prompt IDs but different annotation or mask bytes. It fingerprints the reference inputs used by the scoring calculation, not the entire RGB image dataset, model, or authorship of predictions. No independent-prediction, data-authenticity or public-benchmark performance guarantee is implied. Older schema-v1 reports can be regenerated with this scorer to include the additional fields; the input schema, metric formulas and score CSVs are unchanged. Annotation and mask bytes are still read only after the complete submission has been validated.

The scorer reuses the original benchmark's `point_metrics` and `wilson` functions. It does not compare against a box or full (including occluded) shape. A miss on an occluder remains a miss. See the frozen README and protocol for experiment assumptions and limitations.

## 4. Verify the API with an existing baseline

This is a **replay of existing results**, not a new independent prediction method. It is useful to verify that your environment and submission format match the published evaluation.

```bash
mkdir -p submissions
python - <<'PY'
import csv

with open("results/test_predictions.csv", newline="") as source:
    rows = [r for r in csv.DictReader(source) if r["method"] == "color_shape"]
with open("submissions/reference-replay.csv", "x", newline="") as destination:
    writer = csv.DictWriter(destination, fieldnames=("scene_id", "pred_x", "pred_y"),
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
PY
python score_submission.py score --split test \
  --predictions submissions/reference-replay.csv \
  --output submissions/reference-replay-report
```

The first summary row should report 367/450 hits (81.5556%); per-condition counts, uncertainty ranges and error summaries match the frozen reference (to numerical tolerance). The regression suite checks this plus a JSONL replay of the 14/108 development blind-center results. It does not need to regenerate the dataset.

## Reporting guidance

Report method/model name and version, prediction generation code, any development-set use, data and prompt assumptions, coordinate conversion, and whether public annotations or other results informed your method. Preserve failures and unfavorable conditions; do not report only clean scenes. Use the term "synthetic benchmark result", not a claim of real-world vision-language model performance. Attribution and reproducibility matter more than a leaderboard score.
