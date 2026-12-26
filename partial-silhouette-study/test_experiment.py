import unittest
import numpy as np
from experiment import trim,max_iou
class Tests(unittest.TestCase):
    def test_trim_left_and_right(self):
        m=np.ones((10,10),bool)
        l=trim(m,"left",.3);r=trim(m,"right",.3)
        self.assertEqual(l.sum(),70);self.assertEqual(r.sum(),70)
        self.assertTrue(l[:,3:].all());self.assertTrue(r[:,:7].all())
        self.assertTrue(m.all())
    def test_iou(self):
        a=np.array([[1,1],[0,0]],dtype=bool)
        b=np.array([[1,0],[0,0]],dtype=bool)
        self.assertEqual(max_iou(a,np.stack([b,a])),1)
        self.assertEqual(max_iou(a,np.stack([b])),.5)
    def test_nonempty(self):
        m=np.ones((4,5),bool)
        for side in ("left","right"):
            for f in (.25,.325,.40):self.assertTrue(trim(m,side,f).any())
if __name__=="__main__":unittest.main()
