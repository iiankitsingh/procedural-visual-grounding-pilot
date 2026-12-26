import unittest
import numpy as np
from experiment import alternate_mask,ALTERNATES
from audit import nearest
class TestOccluders(unittest.TestCase):
    def test_mask_deterministic_range_and_containment(self):
        yy,xx=np.indices((128,128));mask=(xx-32)**2+(yy-64)**2<=11**2
        for g in ALTERNATES:
            with self.subTest(geometry=g):
                a,p=alternate_mask(mask,np.random.default_rng(11),g)
                b,q=alternate_mask(mask,np.random.default_rng(11),g)
                self.assertTrue(np.array_equal(a,b));self.assertEqual(p,q)
                self.assertTrue(.21<=(a&mask).sum()/mask.sum()<=.44)
                self.assertFalse(a[:51].any() or a[78:].any())
    def test_horizontal_orientation(self):
        mask=np.zeros((128,128),bool);mask[50:70,50:70]=True
        a,p=alternate_mask(mask,np.random.default_rng(11),"horizontal_edge")
        self.assertTrue(all(len(set(row[50:70]))==1 for row in a[50:70]))
    def test_central_islands_and_disk(self):
        mask=np.zeros((128,128),bool);mask[50:71,50:71]=True
        a,p=alternate_mask(mask,np.random.default_rng(11),"central_band")
        self.assertFalse(a[50,60]);self.assertTrue(a[60,60]);self.assertFalse(a[70,60])
        b,_=alternate_mask(mask,np.random.default_rng(11),"central_disk")
        self.assertTrue(b[60,60]);self.assertFalse(b[50,50])
    def test_integer_centroid_oracle_ties(self):
        mask=np.zeros((5,5),bool);mask[1,1]=mask[1,3]=True
        self.assertEqual(nearest(mask),(1,1))
if __name__=="__main__": unittest.main()
