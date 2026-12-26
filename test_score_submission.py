"""Independent external-submission interface regressions."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from grounding import SIZE, SPLITS
from unittest.mock import patch

from score_submission import (
    FIELDS, SubmissionError, make_template, prompt_ids, score_submission, validate_predictions,
)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def csv(self, contents: str) -> Path:
        p = self.directory / "submission.csv"
        p.write_text(contents, encoding="utf-8")
        return p

    def jsonl(self, contents: str) -> Path:
        p = self.directory / "submission.jsonl"
        p.write_text(contents, encoding="utf-8")
        return p

    def baseline_submission(self, split: str = "test", method: str = "color_shape", reverse=False) -> Path:
        rows = [r for r in read_csv(ROOT / "results" / f"{split}_predictions.csv") if r["method"] == method]
        p = self.directory / f"{split}_baseline.csv"
        with p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(reversed(rows) if reverse else rows)
        return p

    def test_csv_and_jsonl_same_integer_coordinates(self):
        expected = ["a", "b"]
        csv_points = validate_predictions(self.csv("scene_id,pred_x,pred_y\nb,127,0\na,0,127\n"), expected)
        jsonl_points = validate_predictions(self.jsonl(
            '{"scene_id":"a","pred_x":0,"pred_y":127}\n{"scene_id":"b","pred_x":127,"pred_y":0}\n'), expected)
        self.assertEqual(csv_points, jsonl_points)
        self.assertEqual(csv_points, {"a": (0, 127), "b": (127, 0)})

    def test_duplicate_ids_rejected(self):
        p = self.csv("scene_id,pred_x,pred_y\na,1,2\na,2,3\n")
        with self.assertRaisesRegex(SubmissionError, "duplicate scene ID"):
            validate_predictions(p, ["a"])

    def test_missing_ids_rejected(self):
        p = self.csv("scene_id,pred_x,pred_y\na,1,2\n")
        with self.assertRaisesRegex(SubmissionError, "missing 1 required scene ID.*b"):
            validate_predictions(p, ["a", "b"])

    def test_unexpected_ids_rejected(self):
        p = self.csv("scene_id,pred_x,pred_y\na,1,2\n")
        with self.assertRaisesRegex(SubmissionError, "unexpected scene ID"):
            validate_predictions(p, ["b"])

    def test_csv_schema_and_row_width_rejected(self):
        invalid = [
            "scene_id,pred_x,pred_y,confidence\na,1,2,0.5\n",
            "pred_x,pred_y,scene_id\n1,2,a\n",
            "scene_id,pred_x,pred_y\na,1,2,extra\n",
            "scene_id,pred_x,pred_y\na,1\n",
        ]
        for contents in invalid:
            with self.subTest(contents=contents), self.assertRaises(SubmissionError):
                validate_predictions(self.csv(contents), ["a"])

    def test_csv_invalid_coordinates_rejected(self):
        for value in ("", "1.0", "-1", "1e1", "NaN", "inf", "128", " 4", "true", "9"*5000):
            with self.subTest(value=value[:20]), self.assertRaises(SubmissionError):
                validate_predictions(self.csv(f"scene_id,pred_x,pred_y\na,{value},0\n"), ["a"])

    def test_json_invalid_coordinates_rejected(self):
        for value in (True, False, None, 1.0, -1, 128, "4"):
            with self.subTest(value=value), self.assertRaises(SubmissionError):
                validate_predictions(self.jsonl(json.dumps({"scene_id": "a", "pred_x": value, "pred_y": 0})), ["a"])

    def test_json_schema_duplicate_keys_and_parse_errors(self):
        invalid = [
            '{"scene_id":"a","pred_x":1,"pred_x":2,"pred_y":0}',
            '{"scene_id":"a","pred_x":1}',
            '{"scene_id":"a","pred_x":1,"pred_y":2,"target_color":"red"}',
            '[1,2,3]',
            '{bad json}',
            '\n',
        ]
        for contents in invalid:
            with self.subTest(contents=contents), self.assertRaises(SubmissionError):
                validate_predictions(self.jsonl(contents), ["a"])

    def test_templates_use_prompt_only_manifest_and_never_labels(self):
        dataset = self.directory / "minimal_dataset"
        part = dataset / "dev"
        part.mkdir(parents=True)
        (part / "prompts.jsonl").write_text('{"scene_id":"a","image":"image.png","prompt":"Point to the red circle."}\n')
        for ext in (".csv", ".jsonl"):
            out = self.directory / f"template{ext}"
            with patch("score_submission.load_annotations", side_effect=AssertionError("annotation access")):
                make_template(dataset, "dev", out)
            self.assertTrue(out.exists())
            self.assertIn("scene_id", out.read_text())
            self.assertNotIn("image.png", out.read_text())
            self.assertNotIn("target", out.read_text())
            with self.assertRaises(SubmissionError):
                validate_predictions(out, ["a"])  # blank template is not a submission

    def test_selected_split_and_invalid_submission_do_not_read_annotations(self):
        dev = self.baseline_submission("dev")
        out = self.directory / "wrong_split"
        with patch("score_submission.load_annotations", side_effect=AssertionError("annotation access")):
            with self.assertRaisesRegex(SubmissionError, "unexpected scene ID"):
                score_submission(DATASET, "test", dev, out)
        self.assertFalse(out.exists())
        malformed = self.csv("scene_id,pred_x,pred_y\nnot-a-real-id,5,5\n")
        with patch("score_submission.load_annotations", side_effect=AssertionError("annotation access")):
            with self.assertRaises(SubmissionError):
                score_submission(DATASET, "test", malformed, out)
        self.assertFalse(out.exists())

    def test_reference_baseline_replay_matches_frozen_report(self):
        prediction = self.baseline_submission(reverse=True)
        out = self.directory / "report"
        score_submission(DATASET, "test", prediction, out)
        summary = read_csv(out / "summary.csv")
        frozen = [r for r in read_csv(ROOT/"results/test_summary.csv") if r["method"]=="color_shape"]
        self.assertEqual(len(summary), 6)
        overall = summary[0]
        self.assertEqual((int(overall["hits"]), int(overall["scenes"])), (367, 450))
        for actual, expected in zip(summary, frozen):
            for key in ("condition", "hits", "scenes"):
                self.assertEqual(actual[key], expected[key])
            for key in ("hit_rate", "wilson95_low", "wilson95_high", "mean_normalized_error",
                        "median_normalized_error", "median_visible_fraction"):
                self.assertAlmostEqual(float(actual[key]), float(expected[key]), places=12)
        points = read_csv(out / "scores.csv")
        self.assertEqual([r["scene_id"] for r in points], prompt_ids(DATASET, "test"))
        classes = read_csv(out / "class_breakdown.csv")
        circle = next(r for r in classes if r["condition"]=="shifted_clutter" and r["factor"]=="shape" and r["class"]=="circle")
        self.assertEqual((int(circle["hits"]), int(circle["scenes"])), (29, 30))
        self.assertEqual(len(classes), 6 * 9)  # 6 color and 3 shape classes per condition
        metadata = json.loads((out/"metadata.json").read_text())
        self.assertEqual(metadata["prediction_sha256"], hashlib.sha256(prediction.read_bytes()).hexdigest())
        self.assertTrue(metadata["benchmark_annotations_public"])

    def test_valid_jsonl_submission_scores_dev(self):
        rows = [r for r in read_csv(ROOT/"results/dev_predictions.csv") if r["method"]=="blind_center"]
        p = self.jsonl("\n".join(json.dumps({"scene_id":r["scene_id"], "pred_x":int(r["pred_x"]),
                                           "pred_y":int(r["pred_y"])}) for r in rows))
        out = self.directory / "json_report"
        score_submission(DATASET, "dev", p, out)
        first = read_csv(out/"summary.csv")[0]
        self.assertEqual((int(first["hits"]), int(first["scenes"])), (14, 108))

    def make_reference_fixture(self, name, second_pixel=2, visible_fraction=0.5):
        """Two ordinary synthetic reference variants, same prompt IDs and legal points."""
        dataset = self.directory / name
        part = dataset / "dev"
        part.mkdir(parents=True)
        prompts, labels = [], []
        for i, condition in enumerate(SPLITS["dev"][2]):
            sid = f"fixture-{i}"
            prompts.append({"scene_id": sid, "image": sid + ".png", "prompt": "Point to the red circle."})
            labels.append({"scene_id": sid, "split": "dev", "visible_mask": sid + ".png",
                           "target_point_xy": [1, 1], "condition": condition,
                           "target_color": "red", "target_shape": "circle",
                           "visible_fraction": visible_fraction})
            mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
            mask[1, 1] = 255
            p = second_pixel if i == 0 else 2
            mask[p, p] = 255
            Image.fromarray(mask).save(part / (sid + ".png"))
        for path, rows in (("prompts.jsonl", prompts), ("annotations.jsonl", labels)):
            (part / path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return dataset, prompts, labels

    def independent_reference_fields(self, dataset, split):
        part = dataset / split
        prompts = [json.loads(line) for line in (part/"prompts.jsonl").read_text().splitlines()]
        ann = {r["scene_id"]: r for r in (json.loads(line) for line in (part/"annotations.jsonl").read_text().splitlines())}
        sha = lambda b: hashlib.sha256(b).hexdigest()
        digest = lambda v: sha(json.dumps(v, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
        pairs = [{"scene_id": r["scene_id"], "sha256": sha((part/ann[r["scene_id"]]["visible_mask"]).read_bytes())}
                 for r in prompts]
        reference = {"split": split, "prompt_manifest_sha256": sha((part/"prompts.jsonl").read_bytes()),
                     "annotation_manifest_sha256": sha((part/"annotations.jsonl").read_bytes()),
                     "visible_masks_sha256": digest(pairs), "visible_mask_count": len(pairs)}
        return {**reference, "scoring_reference_sha256": digest(reference), "scoring_reference_digest_version": 1}

    def fixture_report(self, dataset, prompts, name, reverse=False):
        prediction = self.directory / (name + ".csv")
        prediction.write_text("scene_id,pred_x,pred_y\n" + "".join(
            f'{r["scene_id"]},2,2\n' for r in (reversed(prompts) if reverse else prompts)), encoding="utf-8")
        out = self.directory / (name + "-report")
        score_submission(dataset, "dev", prediction, out)
        return json.loads((out/"metadata.json").read_text()), read_csv(out/"summary.csv")

    def test_reference_digest_distinguishes_valid_mask_variants(self):
        a, prompts, _ = self.make_reference_fixture("one", second_pixel=2)
        b, _, _ = self.make_reference_fixture("two", second_pixel=3)
        ra, sa = self.fixture_report(a, prompts, "one-p")
        rb, sb = self.fixture_report(b, prompts, "two-p")
        self.assertEqual((int(sa[0]["hits"]), int(sb[0]["hits"])), (2, 1))
        for old_field in ("prediction_sha256", "prompt_manifest_sha256", "annotation_manifest_sha256"):
            self.assertEqual(ra[old_field], rb[old_field])
        self.assertNotEqual(ra["visible_masks_sha256"], rb["visible_masks_sha256"])
        self.assertNotEqual(ra["scoring_reference_sha256"], rb["scoring_reference_sha256"])
        for dataset, result in ((a,ra), (b,rb)):
            expected = self.independent_reference_fields(dataset,"dev")
            self.assertEqual({k:result[k] for k in expected}, expected)

    def test_reference_digest_distinguishes_annotation_variants(self):
        a, prompts, _ = self.make_reference_fixture("anno-one", visible_fraction=0.5)
        b, _, _ = self.make_reference_fixture("anno-two", visible_fraction=0.75)
        ra, _ = self.fixture_report(a, prompts, "anno-one-p")
        rb, _ = self.fixture_report(b, prompts, "anno-two-p")
        self.assertEqual(ra["visible_masks_sha256"], rb["visible_masks_sha256"])
        self.assertNotEqual(ra["annotation_manifest_sha256"], rb["annotation_manifest_sha256"])
        self.assertNotEqual(ra["scoring_reference_sha256"], rb["scoring_reference_sha256"])

    def test_reference_fingerprint_independent_of_prediction_order(self):
        a, prompts, _ = self.make_reference_fixture("order")
        first, sa = self.fixture_report(a,prompts,"order-first")
        last, sb = self.fixture_report(a,prompts,"order-last",reverse=True)
        self.assertNotEqual(first["prediction_sha256"],last["prediction_sha256"])
        self.assertEqual(first["scoring_reference_sha256"],last["scoring_reference_sha256"])
        self.assertEqual(sa,sb)

    def test_invalid_submission_still_reads_no_annotation_or_mask_bytes(self):
        dataset, _, _ = self.make_reference_fixture("prompt-only-invalid")
        bad = self.csv("scene_id,pred_x,pred_y\nunknown,2,2\n")
        reads = []
        original = Path.read_bytes
        def capture(path):
            reads.append(path.resolve())
            return original(path)
        out = self.directory / "prompt-only-invalid-report"
        with patch.object(Path, "read_bytes", capture), self.assertRaises(SubmissionError):
            score_submission(dataset, "dev", bad, out)
        self.assertEqual(set(reads), {bad.resolve(), (dataset/"dev"/"prompts.jsonl").resolve()})
        self.assertFalse(out.exists())

    def test_manifest_and_mask_bytes_read_once_per_report(self):
        dataset, prompts, labels = self.make_reference_fixture("read-once")
        reads = []
        original = Path.read_bytes
        def capture(path):
            reads.append(path.resolve())
            return original(path)
        with patch.object(Path, "read_bytes", capture):
            self.fixture_report(dataset,prompts,"capture")
        expected = [dataset/"dev"/"prompts.jsonl", dataset/"dev"/"annotations.jsonl"]
        expected.extend(dataset/"dev"/r["visible_mask"] for r in labels)
        for path in expected:
            self.assertEqual(reads.count(path.resolve()),1,str(path))

    def test_output_protection_and_cli_failure(self):
        output = self.directory / "template.csv"
        make_template(DATASET, "dev", output)
        with self.assertRaisesRegex(SubmissionError, "already exists"):
            make_template(DATASET, "dev", output)
        with self.assertRaisesRegex(SubmissionError, "outside"):
            make_template(DATASET, "dev", DATASET / "forbidden.csv")
        with self.assertRaisesRegex(SubmissionError, "outside"):
            make_template(DATASET, "dev", ROOT / "results" / "forbidden.csv")
        run = subprocess.run([sys.executable, str(ROOT/"score_submission.py"), "score", "--split",
                              "dev", "--predictions", str(output), "--output", str(self.directory/"invalid")],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn("must be a nonnegative integer pixel", run.stderr)
        self.assertFalse((self.directory/"invalid").exists())


if __name__ == "__main__":
    unittest.main()
