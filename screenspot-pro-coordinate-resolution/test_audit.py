import math
import random
import unittest
from audit import outcomes,valid,float_outcomes

def oracle(box,size,s):
    # Integer cross-product predicate independent of interval rounding.
    a,b,c,d=box;w,h=size
    def hit(x,y,strict=False):
        return (0<=x<=s and 0<=y<=s and
                (a*s<x*w<c*s and b*s<y*h<d*s if strict else
                 a*s<=x*w<=c*s and b*s<=y*h<=d*s))
    pairs=[(x,y) for x in range(s+1) for y in range(s+1)]
    # Ties resolve toward positive infinity, using integer math.
    x=((a+c)*s+w)//(2*w); y=((b+d)*s+h)//(2*h)
    return (any(hit(*p) for p in pairs),hit(x,y),
            all(hit(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1)),
            any(hit(*p,True) for p in pairs),hit(x,y,True))

class Geometry(unittest.TestCase):
    def test_random_oracle(self):
        rng=random.Random(2201)
        for i in range(1200):
            w,h=rng.randint(2,45),rng.randint(2,45)
            a,c=sorted(rng.sample(range(w+1),2)); b,d=sorted(rng.sample(range(h+1),2))
            box=[a,b,c,d];size=[w,h];s=rng.randint(1,20)
            self.assertEqual(outcomes(box,size,s),oracle(box,size,s),(box,size,s))
    def test_boundary(self):
        self.assertEqual(outcomes([0,0,1,1],[10,10],10),(True,True,False,False,False))
    def test_unreachable(self):
        self.assertEqual(outcomes([1,1,2,2],[100,100],10),(False,False,False,False,False))
    def test_robust(self):
        self.assertEqual(outcomes([20,20,80,80],[100,100],10),(True,True,True,True,True))
    def test_invalid(self):
        self.assertFalse(valid([135,-1,151,19],[3840,1080]))
        self.assertTrue(valid([135,0,151,19],[3840,1080]))
    def test_float_control(self):
        self.assertEqual(outcomes([123,455,167,499],[3840,2160],1000),float_outcomes([123,455,167,499],[3840,2160],1000))

if __name__=="__main__":unittest.main()
