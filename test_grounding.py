import unittest

import numpy as np

from grounding import (
    COLORS, COMBOS, CONDITIONS, METHODS, SIZE, SPLITS, make_scene, nearest_centroid,
    parse_prompt, point_metrics, predict, shape_mask, wilson,
)


class GroundingTests(unittest.TestCase):
    def test_scene_is_deterministic(self):
        a = make_scene("test", "shifted_occluded_clutter", 4, 2)
        b = make_scene("test", "shifted_occluded_clutter", 4, 2)
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(a[3:], b[3:])

    def test_split_independence(self):
        *_, dev = make_scene("dev", "clean_sparse", 0, 0)
        *_, test = make_scene("test", "clean_sparse", 0, 0)
        self.assertNotEqual(dev["scene_id"], test["scene_id"])
        self.assertNotEqual(dev["image_sha256"], test["image_sha256"])
        self.assertNotIn("shifted_clutter", SPLITS["dev"][2])
        with self.assertRaises(ValueError):
            make_scene("dev", "occluded_clutter", 0, 0)

    def test_prompt_uniqueness_and_hard_negatives(self):
        for combo_id, combo in enumerate(COMBOS):
            _, _, _, prompt, label = make_scene("test", "clean_clutter", combo_id, 0)
            self.assertEqual(parse_prompt(prompt["prompt"]), combo)
            combos = [(o["color"], o["shape"]) for o in label["objects"]]
            self.assertEqual(len(combos), len(set(combos)))
            self.assertEqual(combos.count(combo), 1)
            self.assertTrue(any(c == combo[0] and s != combo[1] for c, s in combos))
            self.assertTrue(any(c != combo[0] and s == combo[1] for c, s in combos))
            self.assertEqual(len(combos), 8)

    def test_visibility_and_ground_truth_coordinate(self):
        for condition in CONDITIONS:
            _, full, visible, _, label = make_scene("test", condition, 0, 0)
            fraction = visible.sum()/full.sum()
            self.assertFalse(np.any(visible & ~full))
            self.assertAlmostEqual(label["visible_fraction"], fraction)
            self.assertEqual(label["visible_area"], int(visible.sum()))
            x, y = label["target_point_xy"]
            self.assertTrue(visible[y, x])
            if CONDITIONS[condition][3]:
                self.assertTrue(.56 <= fraction <= .79)
            else:
                np.testing.assert_array_equal(full, visible)

    def test_metrics_are_explicit(self):
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[10, 20] = True
        self.assertEqual(point_metrics((20, 10), (20, 10), mask), (1, 0., 0.))
        hit, pixel, normalized = point_metrics((23, 14), (20, 10), mask)
        self.assertEqual(hit, 0)
        self.assertAlmostEqual(pixel, 5.)
        self.assertAlmostEqual(normalized, 5/np.hypot(SIZE-1, SIZE-1))
        with self.assertRaises(ValueError):
            point_metrics((-1, 10), (20, 10), mask)

    def test_image_baseline_uses_shape_and_color(self):
        image = np.full((SIZE, SIZE, 3), 236, dtype=np.uint8)
        target = shape_mask("triangle", 28, 28, 13)
        same_color = shape_mask("circle", 92, 28, 14)
        same_shape = shape_mask("triangle", 28, 92, 13)
        image[target] = COLORS["red"]
        image[same_color] = COLORS["red"]
        image[same_shape] = COLORS["blue"]
        point, fallback = predict(image, "Point to the red triangle.", "color_shape")
        self.assertFalse(fallback)
        self.assertTrue(target[point[1], point[0]])
        point, fallback = predict(image, "Point to the red triangle.", "color_only")
        self.assertFalse(fallback)
        self.assertTrue(same_color[point[1], point[0]])

    def test_center_and_fallback(self):
        image = np.full((SIZE, SIZE, 3), 236, dtype=np.uint8)
        prompt = "Point to the green square."
        self.assertEqual(predict(image, prompt, "blind_center"), ((63, 63), False))
        self.assertEqual(predict(image, prompt, "color_shape"), ((63, 63), True))
        with self.assertRaises(ValueError):
            parse_prompt("find something")
        with self.assertRaises(ValueError):
            predict(image, prompt, "unknown")

    def test_wilson_ranges(self):
        lo, hi = wilson(95, 100)
        self.assertTrue(0 <= lo < .95 < hi <= 1)
        self.assertEqual(wilson(0, 10)[0], 0)
        self.assertAlmostEqual(wilson(10, 10)[1], 1)


if __name__ == "__main__":
    unittest.main()
