import random,unittest
from fractions import Fraction as F
from study import normalized,metrics,make,nearest,valid,exhaustive,float_oracle
class Tests(unittest.TestCase):
 def test_exact_grid(self):
  b=(F(1,4),F(1,4),F(3,4),F(3,4));self.assertEqual(metrics(b,make(b,4,'nearest'),4),(1,1,1))
 def test_ties(self): self.assertEqual(nearest(F(1,8),4),1)
 def test_tiny(self):
  b=(F(13,100),F(13,100),F(14,100),F(14,100));self.assertFalse(valid(make(b,4,'nearest')));self.assertEqual(metrics(b,make(b,4,'nearest'),4),(0,0,None));self.assertEqual(metrics(b,make(b,4,'outward'),4)[1],1)
 def test_edge(self):
  b=normalized([0,2,1,6],(4,8));self.assertEqual(metrics(b,make(b,4,'outward'),4)[1],1)
 def test_exhaustive(self):
  rng=random.Random(20261226)
  for i in range(160):
   den=rng.choice((7,13,23));a,c=sorted(rng.sample(range(den+1),2));b,d=sorted(rng.sample(range(den+1),2));box=tuple(F(v,den) for v in (a,b,c,d));s=rng.randint(2,7)
   self.assertEqual(metrics(box,make(box,s,'oracle'),s)[0],exhaustive(box,s),(box,s))
 def test_float(self):
  b=(F(1,5),F(3,11),F(6,7),F(9,10));q=make(b,20,'oracle');e=metrics(b,q,20);a=float_oracle(b,q,20)
  for x,y in zip(e,a):self.assertAlmostEqual(float(x),y,places=12)
if __name__=='__main__':unittest.main()
