"""Independent external-submission interface regressions."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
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
