import random
import unittest
from fractions import Fraction
from study import fits,independent,points

def brute(box,size,grid,r):
    a,b,c,d=box;w,h=size;nx,ny=grid
    return any(all(a<=Fraction(i*w,nx-1)+dx<=c and b<=Fraction(j*h,ny-1)+dy<=d
                   for dx in (-r,r) for dy in (-r,r))
               for i in range(nx) for j in range(ny))
class StudyTest(unittest.TestCase):
    def test_random(self):
        rng=random.Random(7261)
        for _ in range(700):
            w,h=rng.randint(4,60),rng.randint(4,60)
            a,c=sorted(rng.sample(range(w+1),2));b,d=sorted(rng.sample(range(h+1),2))
            box=[a,b,c,d];grid=(rng.randint(2,12),rng.randint(2,12));r=rng.randint(0,4)
            self.assertEqual(fits(box,(w,h),grid,r),brute(box,(w,h),grid,r))
    def test_budget(self):
        for w,h in ((1,1000),(1000,1),(1920,1080),(1080,1920),(1280,1280)):
            for s in (20,50,100,200):
                nx,ny=points((w,h),s,"aspect")
                self.assertGreaterEqual(min(nx,ny),2);self.assertLessEqual(nx*ny,(s+1)**2)
    def test_square(self):
        for s in (20,50,100,200):self.assertEqual(points((100,100),s,"square"),points((100,100),s,"aspect"))
    def test_eroded_boundary(self):
        self.assertTrue(fits([4,4,12,12],(16,16),(3,3),4))
        self.assertFalse(fits([4,4,12,12],(16,16),(3,3),5))
    def test_exact_decimal(self):
        b=[Fraction(1,10),0,Fraction(9,10),1];self.assertTrue(fits(b,(1,1),(3,3),0))
    def test_independent(self):
        self.assertEqual(fits([10,10,20,20],(100,100),(11,11),2),independent([10,10,20,20],(100,100),(11,11),2))
if __name__=="__main__":unittest.main()
