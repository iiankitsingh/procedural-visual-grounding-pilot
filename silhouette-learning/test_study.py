import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from study import CONDITIONS, SHAPES, digest, generate, cut, shape_mask
ROOT=Path(__file__).resolve().parent
class StudyTests(unittest.TestCase):
    def test_cut_geometry(self):
        m=shape_mask("circle",64,64,15)
        for direction in ((1,0),(0,1),(1,1)):
            for sign in (-1,1):
                c=cut(m,direction,sign,.33)
                self.assertTrue(np.all(c<=m))
                self.assertLess(abs(c.sum()/m.sum()-.67),.05)
                self.assertTrue(c.any())
    def test_generation_replay_and_disjoint(self):
        used=set()
        a=generate(872310,10,used)
        b=generate(872311,10,used)
        self.assertEqual(len(used),60)
        self.assertFalse({r[2] for r in a}&{r[2] for r in b})
        aa=generate(872310,10,set())
        self.assertEqual([(r[2],[digest(m) for m,_ in r[3]]) for r in a],
                         [(r[2],[digest(m) for m,_ in r[3]]) for r in aa])
    def test_results_complete_and_independent_summary(self):
        with (ROOT/"results/predictions.csv").open() as f: rows=list(csv.DictReader(f))
        with (ROOT/"results/summary.csv").open() as f: summary=list(csv.DictReader(f))
        self.assertEqual(len(rows),1440)
        groups=defaultdict(set)
        for row in rows:
            self.assertIn(row["shape"],SHAPES)
            groups[row["full_mask_sha256"]].add(row["condition"])
        self.assertEqual(len(groups),360)
        self.assertTrue(all(c==set(CONDITIONS) for c in groups.values()))
        for s in summary:
            sub=[r for r in rows if r["condition"]==s["condition"]]
            self.assertEqual(Counter(r["shape"] for r in sub),dict.fromkeys(SHAPES,120))
            c=[r for r in sub if r["clean_only"]==r["shape"]]
            a=[r for r in sub if r["vertical_augmented"]==r["shape"]]
            self.assertEqual(len(c),int(s["clean_correct"]))
            self.assertEqual(len(a),int(s["augmented_correct"]))
            gain=sum(r["vertical_augmented"]==r["shape"]!=r["clean_only"] for r in sub)
            loss=sum(r["clean_only"]==r["shape"]!=r["vertical_augmented"] for r in sub)
            self.assertEqual((gain,loss),(int(s["gains"]),int(s["losses"])))
            self.assertAlmostEqual(100*(len(a)-len(c))/len(sub),float(s["delta_pp"]),places=5)
    def test_confusions_and_metadata(self):
        with (ROOT/"results/confusion.csv").open() as f: rows=list(csv.DictReader(f))
        totals=Counter()
        for r in rows: totals[(r["condition"],r["model"],r["truth"])]+=int(r["n"])
        self.assertEqual(len(totals),36);self.assertTrue(all(n==120 for n in totals.values()))
        m=json.loads((ROOT/"results/metadata.json").read_text())
        self.assertEqual((m["training_bases"],m["test_bases"],m["full_mask_cross_split_overlap"]),(600,360,0))
if __name__=="__main__": unittest.main()
