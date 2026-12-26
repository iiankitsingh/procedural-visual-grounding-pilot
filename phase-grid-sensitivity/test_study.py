import random,unittest,math
from fractions import Fraction as F
import numpy as np
from study import *
class TestPhase(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(mod_intervals((F(3),F(5),10),3),((F(9,10),F(1)),(F(0),F(1,2))))
    def test_zero_width(self):
        ax=(F(5),F(5),10)
        self.assertEqual(mod_intervals(ax,3),())
        self.assertTrue(axis_ok(ax,3,"mid"))
    def test_full(self):
        self.assertEqual(mod_intervals((F(2),F(6),10),3),FULL)
    def test_direct(self):
        rng=random.Random(11)
        for _ in range(700):
            d=rng.randrange(1,100);n=rng.randrange(2,20)
            a,b=sorted(rng.sample(range(d*4+1),2));a,b=F(a,4),F(b,4)
            phi=F(rng.randrange(1,71),73);axis=(a,b,d)
            for mode in ("end","mid","phase"):self.assertEqual(axis_ok(axis,n,mode,phi),direct_axis(axis,n,mode,phi))
            intervals=mod_intervals(axis,n)
            if phi not in {p for i in intervals for p in i}:self.assertEqual(axis_ok(axis,n,"phase",phi),any(l<phi<h for l,h in intervals))
    def test_identical_targets(self):
        a=((F(0),F(1,2)),);infos=[(a,a,F(1,4))]*2
        h,probes,skip,*_=distribution(infos,[(F(1,4),F(1,4)),(F(3,4),F(3,4))])
        np.testing.assert_allclose(h,[.75,0,.25]);self.assertEqual(probes,{0:2,1:0});self.assertEqual(skip,0)
    def test_small_brute(self):
        rng=random.Random(21)
        for _ in range(20):
            n=4;axes=[]
            for k in range(5):
                ax=[]
                for _ in range(2):
                    lo,hi=sorted(rng.sample(range(0,17),2));ax.append((F(lo,4),F(hi,4),4))
                axes.append(ax)
            infos=[phase_info(ax,n) for ax in axes]
            hist,*_=distribution(infos)
            xb=sorted({F(0),F(1)}|{v for x,y,p in infos for i in x for v in i})
            yb=sorted({F(0),F(1)}|{v for x,y,p in infos for i in y for v in i})
            brute=[F(0)]*6
            for a,b in zip(xb,xb[1:]):
                for c,d in zip(yb,yb[1:]):
                    phases=((a+b)/2,(c+d)/2);k=sum(direct_point(ax,n,"phase",phases) for ax in axes)
                    brute[k]+=(b-a)*(d-c)
            np.testing.assert_allclose(hist,[float(x) for x in brute],atol=1e-12)
if __name__=="__main__":unittest.main()
