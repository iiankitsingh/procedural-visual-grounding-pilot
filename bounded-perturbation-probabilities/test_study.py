import random, unittest
from fractions import Fraction as F
from study import cdf, nearest, probability, independent, axis_prob, KINDS

class Geometry(unittest.TestCase):
    def test_cdf_endpoints(self):
        for kind in KINDS:
            self.assertEqual(cdf(F(-4),4,kind),0)
            self.assertEqual(cdf(F(4),4,kind),1)
            self.assertEqual(cdf(F(0),4,kind),F(1,2))
    def test_cdf_symmetry(self):
        for k in KINDS:
            for x in range(-6,7):
                self.assertEqual(cdf(F(x),4,k)+cdf(F(-x),4,k),1)
    def test_known_probabilities(self):
        self.assertEqual(axis_prob(F(4),F(6),F(5),2,"uniform"),F(1,2))
        self.assertEqual(axis_prob(F(4),F(6),F(5),2,"triangular"),F(3,4))
        self.assertEqual(probability((3,3,7,7),(10,10),2,2,"uniform"),1)
    def test_ties(self):
        self.assertEqual(nearest(F(2),F(3),10,2),0)
        self.assertEqual(nearest(F(7),F(8),10,2),5)
    def test_random_exhaustive(self):
        rng=random.Random(25321)
        for _ in range(180):
            w,h=rng.randint(5,30),rng.randint(5,30)
            a,c=sorted(rng.sample(range(w+1),2));b,d=sorted(rng.sample(range(h+1),2))
            s,r=rng.randint(1,7),rng.randint(1,8)
            box=(a,b,c,d)
            for k in KINDS:
                expected=max(axis_prob(F(a),F(c),F(i*w,s),r,k)*axis_prob(F(b),F(d),F(j*h,s),r,k)
                             for i in range(s+1) for j in range(s+1))
                got=probability(box,(w,h),s,r,k)
                self.assertEqual(got,expected)
                self.assertAlmostEqual(float(got),independent(box,(w,h),s,r,k),places=11)
if __name__=="__main__":unittest.main()
