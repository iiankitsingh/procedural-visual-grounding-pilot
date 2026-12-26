"""Regression checks for the frozen holdout and annotation-free ranking geometry."""
import os
from pathlib import Path
import unittest

import numpy as np

from experiment import (
    BOUNDARIES, binding, cell_bounds, cell_of, classical_scores, holdout, load_benchmark,
    prompt_texts, propose, ranking_controls,
)

BENCHMARK = Path(os.environ.get("BENCHMARK_ROOT", "../visual_grounding_public_verify"))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = load_benchmark(BENCHMARK)

    def test_holdout_balanced_without_annotations(self):
        split, rows = holdout(BENCHMARK)
        self.assertEqual(split, "test")
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({r["scene_id"] for r in rows}), 120)
        counts = {}
        for row in rows:
            self.assertEqual(set(row), {"image","prompt","scene_id"})
            key = (row["scene_id"].split("-")[1],row["prompt"])
            counts[key] = counts.get(key,0)+1
        self.assertEqual(len(counts),90)
        self.assertEqual(set(counts.values()), {1,2})
        for condition in {key[0] for key in counts}:
            matching=[r for r in rows if r["scene_id"].split("-")[1]==condition]
            self.assertEqual(len(matching),24)
            from collections import Counter
            colors,shapes=zip(*(self.benchmark.parse_prompt(r["prompt"]) for r in matching))
            self.assertEqual(set(Counter(colors).values()),{4})
            self.assertEqual(set(Counter(shapes).values()),{8})

    def test_grid_covers_every_pixel_once(self):
        covered = np.zeros((128,128),dtype=np.uint8)
        for i in range(9):
            x0,y0,x1,y1=cell_bounds(i)
            covered[y0:y1,x0:x1]+=1
            self.assertEqual(cell_of(x0,y0),i)
            self.assertEqual(cell_of(x1-1,y1-1),i)
        np.testing.assert_array_equal(covered,np.ones((128,128)))
        with self.assertRaises(ValueError):
            cell_of(128,0)

    def test_prompt_templates_exact(self):
        self.assertEqual(prompt_texts("Point to the red triangle.",self.benchmark),
                         ("a red triangle","a red shape","a triangle"))
        with self.assertRaises(ValueError):
            prompt_texts("point to a car",self.benchmark)

    def test_empty_crop_fallback_points_inside_cells(self):
        crops, proposals=propose(np.full((128,128,3),235,dtype=np.uint8),self.benchmark)
        self.assertEqual(len(crops),9)
        self.assertEqual(len(proposals),9)
        for p in proposals:
            self.assertEqual(p["area"],0)
            self.assertEqual(cell_of(p["x"],p["y"]),p["cell"])

    def test_candidates_include_visible_points_and_hard_negative(self):
        b=self.benchmark
        image=np.full((128,128,3),235,dtype=np.uint8)
        target=b.shape_mask("triangle",22,22,13)
        distractor=b.shape_mask("circle",64,22,14)
        image[target]=b.COLORS["red"]
        image[distractor]=b.COLORS["red"]
        _,c=propose(image,b)
        ranking=ranking_controls(c,"Point to the red triangle.",b)
        self.assertEqual(ranking["classical_matched"],0)
        self.assertEqual(ranking["image_only_rank"],1)
        self.assertTrue(target[c[0]["y"],c[0]["x"]])
        self.assertTrue(distractor[c[1]["y"],c[1]["x"]])

    def test_ranking_controls_are_separated(self):
        b=self.benchmark
        blank=np.full((128,128,3),235,dtype=np.uint8)
        image=blank.copy()
        image[b.shape_mask("square",106,106,13)]=b.COLORS["blue"]
        _,c1=propose(blank,b)
        _,c2=propose(image,b)
        p1="Point to the blue square."
        p2="Point to the red circle."
        self.assertEqual(ranking_controls(c1,p1,b)["text_only_rank"],ranking_controls(c2,p1,b)["text_only_rank"])
        self.assertEqual(ranking_controls(c2,p1,b)["image_only_rank"],ranking_controls(c2,p2,b)["image_only_rank"])
        self.assertEqual(ranking_controls(c1,p1,b)["classical_matched"],0)

    def test_binding_categories_exhaustive(self):
        combo=("red","circle")
        self.assertEqual(binding(combo,combo),"correct")
        self.assertEqual(binding(combo,("red","triangle")),"color_only_correct")
        self.assertEqual(binding(combo,("blue","circle")),"shape_only_correct")
        self.assertEqual(binding(combo,("blue","triangle")),"neither_correct")
        self.assertEqual(binding(combo,None),"empty")

    def test_decomposed_proposal_recall_can_fail(self):
        b=self.benchmark
        image=np.full((128,128,3),235,dtype=np.uint8)
        _,c=propose(image,b)
        mask=np.zeros((128,128),bool)
        mask[0,0]=True
        self.assertFalse(any(mask[p["y"],p["x"]] for p in c))

    def test_shape_classical_scores_prioritize_color(self):
        c=[{"area":5,"estimated_color":"blue","iou_triangle":1.},
           {"area":5,"estimated_color":"red","iou_triangle":.1},
           {"area":0,"estimated_color":"","iou_triangle":0.}]
        self.assertEqual(int(np.argmax(classical_scores(c,"red","triangle"))),1)


if __name__=="__main__":
    unittest.main()
