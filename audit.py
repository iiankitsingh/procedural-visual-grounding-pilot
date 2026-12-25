"""Check all procedural dataset records and independently recompute evaluation metrics."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from grounding import COMBOS, CONDITIONS, METHODS, SIZE, SPLITS, shape_mask

ROOT = Path(__file__).parent


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def csvrows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def assert_close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)


def audit():
    global_ids, global_images = set(), set()
    all_classes = []
    for split, (_, replicate_count, conditions) in SPLITS.items():
        directory = ROOT / "dataset" / split
        prompts = jsonl(directory / "prompts.jsonl")
        annotations = jsonl(directory / "annotations.jsonl")
        ids = {a["scene_id"] for a in annotations}
        assert len(prompts) == len(annotations) == len(ids) == len(COMBOS)*len(conditions)*replicate_count
        assert not ids & global_ids
        global_ids |= ids
        annotation_by_id = {a["scene_id"]: a for a in annotations}
        counts = Counter()
        masks = {}
        for p in prompts:
            assert set(p) == {"scene_id", "image", "prompt"}
            a = annotation_by_id[p["scene_id"]]
            assert a["split"] == split and a["condition"] in conditions
            combo = (a["target_color"], a["target_shape"])
            assert p["prompt"] == f"Point to the {combo[0]} {combo[1]}."
            counts[a["condition"], combo] += 1
            rgb = np.asarray(Image.open(directory / p["image"]).convert("RGB"))
            full = np.asarray(Image.open(directory / a["full_mask"])) > 0
            visible = np.asarray(Image.open(directory / a["visible_mask"])) > 0
            assert rgb.shape == (SIZE, SIZE, 3)
            assert full.shape == visible.shape == (SIZE, SIZE)
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            assert digest == a["image_sha256"] and digest not in global_images
            global_images.add(digest)
            assert not np.any(visible & ~full)
            assert int(full.sum()) == a["full_area"] and int(visible.sum()) == a["visible_area"]
            assert_close(a["visible_fraction"], visible.sum()/full.sum())
            assert .56 <= a["visible_fraction"] <= .79 if CONDITIONS[a["condition"]][3] else a["visible_fraction"] == 1.
            x, y = a["target_point_xy"]
            assert visible[y, x]
            masks[a["scene_id"]] = visible
            # Verify geometry and target identity independently from prompt metadata.
            combos = [(o["color"], o["shape"]) for o in a["objects"]]
            assert len(combos) == len(set(combos)) == CONDITIONS[a["condition"]][1] + 1
            assert combos.count(combo) == 1
            assert any(c == combo[0] and s != combo[1] for c, s in combos)
            assert any(c != combo[0] and s == combo[1] for c, s in combos)
            occupied = np.zeros_like(full)
            for obj in a["objects"]:
                obj_mask = shape_mask(obj["shape"], *obj["center"], obj["radius"], obj["angle_rad"])
                assert not np.any(occupied & obj_mask)
                occupied |= obj_mask
                if obj["role"] == "target":
                    np.testing.assert_array_equal(obj_mask, full)
        assert len(counts) == len(COMBOS)*len(conditions)
        assert set(counts.values()) == {replicate_count}
        predictions = csvrows(ROOT / "results" / f"{split}_predictions.csv")
        scores = csvrows(ROOT / "results" / f"{split}_scores.csv")
        assert len(predictions) == len(scores) == len(ids)*len(METHODS)
        predictions_by_id = {(p["scene_id"], p["method"]): p for p in predictions}
        assert len(predictions_by_id) == len(predictions)
        groups, strata, seen = defaultdict(list), defaultdict(list), set()
        for row in scores:
            key = (row["scene_id"], row["method"])
            assert key not in seen
            seen.add(key)
            p = predictions_by_id[key]
            for field in ("pred_x", "pred_y", "fallback"):
                assert row[field] == p[field]
            a = annotation_by_id[row["scene_id"]]
            x, y = int(p["pred_x"]), int(p["pred_y"])
            assert 0 <= x < SIZE and 0 <= y < SIZE
            hit = int(masks[a["scene_id"]][y, x])
            assert int(row["hit"]) == hit
            distance = math.hypot(x-a["target_point_xy"][0], y-a["target_point_xy"][1])
            assert_close(row["pixel_error"], distance)
            assert_close(row["normalized_error"], distance/math.hypot(SIZE-1, SIZE-1))
            assert row["condition"] == a["condition"]
            assert row["target_color"] == a["target_color"] and row["target_shape"] == a["target_shape"]
            assert_close(row["visible_fraction"], a["visible_fraction"])
            for c in (a["condition"], "overall"):
                groups[c, row["method"]].append(row)
            for factor, klass in (("shape", a["target_shape"]), ("color", a["target_color"])):
                strata[a["condition"], row["method"], factor, klass].append(row)
        for summary in csvrows(ROOT / "results" / f"{split}_summary.csv"):
            rows = groups[summary["condition"], summary["method"]]
            hits, total = sum(int(r["hit"]) for r in rows), len(rows)
            assert hits == int(summary["hits"]) and total == int(summary["scenes"])
            assert_close(summary["hit_rate"], hits/total)
            assert_close(summary["mean_normalized_error"], statistics.fmean(float(r["normalized_error"]) for r in rows))
            assert_close(summary["median_normalized_error"], statistics.median(float(r["normalized_error"]) for r in rows))
            assert_close(summary["median_visible_fraction"], statistics.median(float(r["visible_fraction"]) for r in rows))
            assert int(summary["fallbacks"]) == sum(int(r["fallback"]) for r in rows)
            lo, hi = float(summary["wilson95_low"]), float(summary["wilson95_high"])
            assert -1e-12 <= lo <= hits/total+1e-12 and hits/total-1e-12 <= hi <= 1+1e-12
        for (condition, method, factor, klass), rows in sorted(strata.items()):
            hits = sum(int(r["hit"]) for r in rows)
            all_classes.append({"split": split, "condition": condition, "method": method,
                                "factor": factor, "class": klass, "scenes": len(rows),
                                "hits": hits, "hit_rate": hits/len(rows),
                                "mean_normalized_error": statistics.fmean(float(r["normalized_error"]) for r in rows)})
        print(f"{split}: {len(ids)} unique images, balanced prompts, valid masks, {len(scores)} prediction records and summary metrics verified.")
    assert len(global_ids) == len(global_images) == 558
    with (ROOT/"results"/"class_breakdown.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_classes[0]))
        writer.writeheader()
        writer.writerows(all_classes)
    print("Audit passed: no exact pixel-image or scene-ID duplicates across splits.")


if __name__ == "__main__":
    audit()
