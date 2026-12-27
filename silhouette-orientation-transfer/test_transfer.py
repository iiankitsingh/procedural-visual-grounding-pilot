import csv,json,unittest
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from transfer import CONDITIONS, SHAPES, DIRECTIONS, training_indices, generate, cut, shape_mask
ROOT=Path(__file__).parent
class TransferTests(unittest.TestCase):
    def test_training_budget_balance(self):
        idx=training_indices()
        self.assertEqual(len(idx),720)
        for j in range(3): self.assertEqual(Counter(idx[j*240:(j+1)*240]),dict.fromkeys(range(1,5),60))
        np.testing.assert_array_equal(idx,training_indices())
    def test_cut_and_split_geometry(self):
        m=shape_mask("circle",64,64,17)
        for d in DIRECTIONS:
            c=cut(m,d,1,.33)
            self.assertTrue(np.all(c<=m));self.assertLess(abs(c.sum()/m.sum()-.67),.07)
        used=set();a=generate(872410,4,used);b=generate(872411,4,used)
        self.assertEqual(len(used),24);self.assertFalse({r[2] for r in a}&{r[2] for r in b})
    def test_results_complete_and_paired_summaries(self):
        with (ROOT/"results/predictions.csv").open() as f: rows=list(csv.DictReader(f))
        with (ROOT/"results/summary.csv").open() as f: summaries=list(csv.DictReader(f))
        self.assertEqual(len(rows),3240)
        groups=defaultdict(set)
        for r in rows: groups[r["full_mask_sha256"]].add(r["condition"])
        self.assertEqual(len(groups),360)
        self.assertTrue(all(c==set(CONDITIONS) for c in groups.values()))
        for s in summaries:
            label=s["condition"]; cs=CONDITIONS[5:] if label=="heldout_oblique" else CONDITIONS[1:5] if label=="trained_directions" else (label,)
            sub=[r for r in rows if r["condition"] in cs]
            self.assertEqual(len(sub),int(s["n"]))
            self.assertEqual(Counter(r["shape"] for r in sub),dict.fromkeys(SHAPES,120*len(cs)))
            a=sum(r["diverse"]==r["shape"] for r in sub);b=sum(r["vertical_only"]==r["shape"] for r in sub)
            self.assertEqual((a,b),(int(s["diverse_correct"]),int(s["vertical_correct"])))
            self.assertAlmostEqual(100*(a-b)/len(sub),float(s["delta_pp"]),places=5)
            self.assertEqual(sum(r["diverse"]==r["shape"]!=r["vertical_only"] for r in sub),int(s["gains"]))
            self.assertEqual(sum(r["vertical_only"]==r["shape"]!=r["diverse"] for r in sub),int(s["losses"]))
    def test_metadata_and_class_totals(self):
        m=json.loads((ROOT/"results/metadata.json").read_text())
        self.assertEqual((m["prior_bases"],m["training_bases"],m["test_bases"],m["full_mask_overlap"]),(960,720,360,0))
        with (ROOT/"results/class_breakdown.csv").open() as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),27);self.assertTrue(all(int(r["n"])==120 for r in rows))
if __name__=="__main__": unittest.main()
