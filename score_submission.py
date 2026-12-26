"""Validate and score third-party integer-pixel pointing predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import statistics

import numpy as np
from PIL import Image

from grounding import SIZE, SPLITS, point_metrics, wilson, write_csv

SCHEMA_VERSION = 1
FIELDS = ("scene_id", "pred_x", "pred_y")
INTEGER_TEXT = re.compile(r"[0-9]+")
PROJECT_ROOT = Path(__file__).resolve().parent


class SubmissionError(ValueError):
    """A malformed prediction, manifest, or output location."""


def split_directory(dataset: Path, split: str) -> Path:
    if split not in SPLITS:
        raise SubmissionError(f"unknown split: {split}")
    return dataset / split


def read_jsonl_payload(payload: bytes) -> list[dict]:
    """Parse the captured manifest bytes used for both scoring and provenance."""
    with io.StringIO(payload.decode("utf-8"), newline=None) as handle:
        return [json.loads(line) for line in handle]


def canonical_digest(value: object) -> str:
    """Digest a compact, key-sorted ASCII JSON representation (no newline)."""
    serialized = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("ascii")).hexdigest()


def prompt_ids(dataset: Path, split: str, payload: bytes | None = None) -> list[str]:
    """Read only the prompt manifest, not annotations or target masks."""
    directory = split_directory(dataset, split)
    prompts = read_jsonl_payload((directory / "prompts.jsonl").read_bytes() if payload is None else payload)
    ids = [row.get("scene_id") for row in prompts]
    if not ids or any(not isinstance(i, str) or not i for i in ids):
        raise SubmissionError("prompt manifest must contain nonempty scene IDs")
    if len(set(ids)) != len(ids):
        raise SubmissionError("duplicate scene ID in prompt manifest")
    return ids


def file_format(path: Path) -> str:
    extension = path.suffix.lower()
    if extension not in {".csv", ".jsonl"}:
        raise SubmissionError("submission filename must end in .csv or .jsonl")
    return extension


def ensure_new_output(path: Path, dataset: Path) -> None:
    """Protect source datasets and archived results from accidental writes."""
    resolved = path.resolve()
    protected = (dataset.resolve(), (PROJECT_ROOT / "results").resolve())
    if any(resolved.is_relative_to(root) for root in protected):
        raise SubmissionError("output must be outside the dataset and archived results directories")
    if path.exists() or path.is_symlink():
        raise SubmissionError(f"output already exists: {path}")


def make_template(dataset: Path, split: str, output: Path) -> None:
    """Emit only scene IDs and blank coordinate fields from the prompt manifest."""
    fmt = file_format(output)
    ids = prompt_ids(dataset, split)
    ensure_new_output(output, dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        if fmt == ".csv":
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows((identifier, "", "") for identifier in ids)
        else:
            for identifier in ids:
                handle.write(json.dumps({"scene_id": identifier, "pred_x": None, "pred_y": None}) + "\n")


def json_unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise SubmissionError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def raw_predictions(path: Path, payload: bytes):
    """Yield records along with line numbers, validating the exact schema."""
    fmt = file_format(path)
    with io.StringIO(payload.decode("utf-8"), newline="") as handle:
        if fmt == ".csv":
            reader = csv.reader(handle, strict=True)
            if tuple(next(reader, [])) != FIELDS:
                raise SubmissionError("CSV header must be exactly scene_id,pred_x,pred_y")
            for row in reader:
                if len(row) != len(FIELDS):
                    raise SubmissionError(f"line {reader.line_num}: expected exactly three fields")
                yield reader.line_num, dict(zip(FIELDS, row)), fmt
        else:
            for line_num, line in enumerate(handle, 1):
                try:
                    row = json.loads(line, object_pairs_hook=json_unique_object)
                except (ValueError, SubmissionError) as exc:
                    raise SubmissionError(f"line {line_num}: invalid JSONL: {exc}") from exc
                if not isinstance(row, dict) or set(row) != set(FIELDS):
                    raise SubmissionError(f"line {line_num}: JSON object must contain exactly {', '.join(FIELDS)}")
                yield line_num, row, fmt


def coordinate(value: object, fmt: str, field: str, line_num: int) -> int:
    if fmt == ".csv":
        if not isinstance(value, str) or not INTEGER_TEXT.fullmatch(value):
            raise SubmissionError(f"line {line_num}: {field} must be a nonnegative integer pixel")
        # Check length before int conversion to avoid pathological numeric fields.
        digits = value.lstrip("0") or "0"
        if len(digits) > len(str(SIZE - 1)):
            raise SubmissionError(f"line {line_num}: {field} out of bounds [0, {SIZE-1}]")
        value = int(digits)
    elif type(value) is not int:  # JSON bool is not a pixel coordinate.
        raise SubmissionError(f"line {line_num}: {field} must be an integer pixel")
    if not 0 <= value < SIZE:
        raise SubmissionError(f"line {line_num}: {field} out of bounds [0, {SIZE-1}]")
    return value


def validate_predictions(path: Path, expected_ids: list[str], payload: bytes | None = None) -> dict[str, tuple[int, int]]:
    """Reject missing, duplicate, unexpected and malformed predictions in full."""
    expected = set(expected_ids)
    points = {}
    for line_num, row, fmt in raw_predictions(path, path.read_bytes() if payload is None else payload):
        identifier = row["scene_id"]
        if not isinstance(identifier, str) or identifier not in expected:
            raise SubmissionError(f"line {line_num}: unexpected scene ID {identifier!r}")
        if identifier in points:
            raise SubmissionError(f"line {line_num}: duplicate scene ID {identifier!r}")
        points[identifier] = (coordinate(row["pred_x"], fmt, "pred_x", line_num),
                              coordinate(row["pred_y"], fmt, "pred_y", line_num))
    missing = [identifier for identifier in expected_ids if identifier not in points]
    if missing:
        examples = ", ".join(missing[:5])
        raise SubmissionError(f"missing {len(missing)} required scene ID(s): {examples}")
    return points


def load_annotations(dataset: Path, split: str, expected_ids: list[str],
                     payload: bytes | None = None) -> dict[str, dict]:
    directory = split_directory(dataset, split)
    rows = read_jsonl_payload((directory / "annotations.jsonl").read_bytes() if payload is None else payload)
    by_id = {row["scene_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(expected_ids):
        raise SubmissionError("annotation manifest IDs do not match prompt manifest")
    if any(row["split"] != split for row in rows):
        raise SubmissionError("annotation manifest contains another split")
    return by_id


def mask_with_digest(directory: Path, relative: str) -> tuple[np.ndarray, str]:
    """Read one visible mask and fingerprint the exact image bytes decoded."""
    path = (directory / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(directory.resolve()):
        raise SubmissionError("visible-mask path escapes split directory")
    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as file:
        pixels = np.asarray(file)
    if pixels.shape != (SIZE, SIZE) or not np.isin(pixels, (0, 255)).all():
        raise SubmissionError(f"invalid binary mask: {relative}")
    return pixels > 0, hashlib.sha256(payload).hexdigest()


def safe_mask(directory: Path, relative: str) -> np.ndarray:
    """Return the validated visible mask, preserving the original helper API."""
    return mask_with_digest(directory, relative)[0]


def aggregate(rows: list[dict]) -> dict[str, float | int]:
    hits, total = sum(r["hit"] for r in rows), len(rows)
    low, high = wilson(hits, total)
    return {"scenes": total, "hits": hits, "hit_rate": hits / total,
            "wilson95_low": low, "wilson95_high": high,
            "mean_normalized_error": statistics.fmean(r["normalized_error"] for r in rows),
            "median_normalized_error": statistics.median(r["normalized_error"] for r in rows),
            "median_visible_fraction": statistics.median(r["visible_fraction"] for r in rows)}


def score_submission(dataset: Path, split: str, predictions: Path, output: Path) -> None:
    # Validate the whole submission against prompt-only IDs before reading any labels.
    directory = split_directory(dataset, split)
    prompt_bytes = (directory / "prompts.jsonl").read_bytes()
    ids = prompt_ids(dataset, split, prompt_bytes)
    prediction_bytes = predictions.read_bytes()
    points = validate_predictions(predictions, ids, prediction_bytes)
    ensure_new_output(output, dataset)
    annotation_bytes = (directory / "annotations.jsonl").read_bytes()
    labels = load_annotations(dataset, split, ids, annotation_bytes)
    records = []
    mask_entries = []
    for identifier in ids:  # canonical ordering, independent of submission row order
        label = labels[identifier]
        visible, mask_digest = mask_with_digest(directory, label["visible_mask"])
        mask_entries.append({"scene_id": identifier, "sha256": mask_digest})
        tx, ty = label["target_point_xy"]
        if not (type(tx) is int and type(ty) is int and 0 <= tx < SIZE and 0 <= ty < SIZE
                and visible[ty, tx]):
            raise SubmissionError(f"invalid visible target point for {identifier}")
        point = points[identifier]
        hit, pixels, normalized = point_metrics(point, (tx, ty), visible)
        records.append({"scene_id": identifier, "pred_x": point[0], "pred_y": point[1],
                        "split": split, "condition": label["condition"],
                        "target_color": label["target_color"], "target_shape": label["target_shape"],
                        "visible_fraction": label["visible_fraction"], "hit": hit,
                        "pixel_error": pixels, "normalized_error": normalized})
    summary, classes = [], []
    for condition in ("overall", *SPLITS[split][2]):
        rows = [r for r in records if condition == "overall" or r["condition"] == condition]
        if not rows:
            raise SubmissionError(f"missing benchmark condition: {condition}")
        summary.append({"split": split, "condition": condition, **aggregate(rows)})
        for factor in ("color", "shape"):
            key = f"target_{factor}"
            for target_class in sorted({r[key] for r in rows}):
                subset = [r for r in rows if r[key] == target_class]
                classes.append({"split": split, "condition": condition, "factor": factor,
                                "class": target_class, **aggregate(subset)})
    # No output files are made until validation and scoring completed successfully.
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "scores.csv", records)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "class_breakdown.csv", classes)
    scoring_reference = {
        "split": split,
        "prompt_manifest_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "annotation_manifest_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
        "visible_masks_sha256": canonical_digest(mask_entries),
        "visible_mask_count": len(mask_entries),
    }
    metadata = {"schema_version": SCHEMA_VERSION, "split": split, "scenes": len(ids),
                "prediction_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
                "prompt_manifest_sha256": scoring_reference["prompt_manifest_sha256"],
                "annotation_manifest_sha256": scoring_reference["annotation_manifest_sha256"],
                "visible_masks_sha256": scoring_reference["visible_masks_sha256"],
                "visible_mask_count": scoring_reference["visible_mask_count"],
                "scoring_reference_sha256": canonical_digest(scoring_reference),
                "scoring_reference_digest_version": 1,
                "coordinates": "integer x,y pixels, top-left origin, inclusive 0..127",
                "metric": "visible-mask hit, Euclidean error to visible reference point, normalized by image diagonal",
                "uncertainty": "pointwise descriptive 95% Wilson interval",
                "benchmark_annotations_public": True}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("template", "score"):
        sub = commands.add_parser(action)
        sub.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "dataset")
        sub.add_argument("--split", choices=tuple(SPLITS), required=True)
        sub.add_argument("--output", type=Path, required=True)
        if action == "score":
            sub.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "template":
            make_template(args.dataset, args.split, args.output)
        else:
            score_submission(args.dataset, args.split, args.predictions, args.output)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(2, f"submission error: {exc}\n")
    print(f"{args.action} complete: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
