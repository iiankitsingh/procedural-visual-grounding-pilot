import pathlib, tempfile, unittest
import numpy as np
import study as m
SOURCE=pathlib.Path(__file__).resolve().parents[2]/'abstention-source'
class TestStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):m.load(SOURCE)
    def test_negatives_are_absent_and_have_hard_distractors(self):
        for sp,n in m.SPLITS.items():
            for ref in range(18):
                for rep in range(n):
                    base=m.layout(sp,ref,rep);pairs=[(o['color'],o['shape']) for o in base['objects']];q=base['queries'];self.assertEqual(len(set(pairs)),8);self.assertEqual(pairs.count((q[0]['color'],q[0]['shape'])),1)
                    for x in q[1:]:self.assertNotIn((x['color'],x['shape']),pairs)
                    self.assertTrue(any(p[0]==q[0]['color'] and p[1]!=q[0]['shape'] for p in pairs));self.assertTrue(any(p[0]!=q[0]['color'] and p[1]==q[0]['shape'] for p in pairs))
    def test_render_deterministic(self):
        b=m.layout('dev',0,0)
        for cond in m.CONDS:
            i,v,_=m.render(b,cond);j,w,_=m.render(b,cond);self.assertTrue(np.array_equal(i,j));self.assertTrue(np.array_equal(v,w));self.assertTrue(v.any())
    def test_utility_points_vs_absence(self):
        rows=[{'present':1,'hit':1},{'present':1,'hit':0},{'present':0,'hit':0},{'present':0,'hit':0}];self.assertEqual(m.utility(rows,[True,True,True,True]),.25);self.assertEqual(m.utility(rows,[True,False,False,False]),.75);self.assertEqual(m.utility(rows,[False]*4),.5)
if __name__=='__main__':unittest.main()
