import unittest
from fractions import Fraction as F
import numpy as np
import audit
import study

class Controls(unittest.TestCase):
    def test_exact_iou(self):
        a=np.array([[1,1],[0,0]],dtype=bool);b=np.array([[1,0],[0,1]],dtype=bool)
        self.assertEqual(study.exact_iou(a,b),F(1,3))
    def test_unordered_mask_bijection(self):
        a=np.array([[1,0],[0,0]],dtype=bool);b=np.array([[0,1],[0,0]],dtype=bool)
        self.assertTrue(study.bijection([a,b],[b,a]));self.assertFalse(study.bijection([a,b],[a,a]));self.assertFalse(study.bijection([a],[a,b]))
    def test_centroid_exact_tie(self):
        mask=np.array([[1,0,1]],dtype=bool)
        self.assertTrue(study.centroid_ok(mask,(0,0)));self.assertTrue(study.centroid_ok(mask,(2,0)));self.assertFalse(study.centroid_ok(mask,(1,0)))
    def test_rank_matches_original_on_simple_shapes(self):
        square=study.v.shape_mask('square',32,32,12);circle=study.v.shape_mask('circle',96,96,12)
        idx,score=study.choose([circle,square],'square')
        self.assertEqual(idx,1);self.assertEqual(score[1],1);self.assertLess(score[0],1)
    def test_area_matching_exact_nearest(self):
        base={'objects':[{}, {'center':[32,32],'radius':14}]};mask=study.v.shape_mask('triangle',32,32,14,.25)
        chosen=study.area_radius(base,mask)
        errors={r:abs(int(study.v.shape_mask('circle',32,32,r).sum())-int(mask.sum())) for r in range(5,15)}
        self.assertEqual(chosen,min(errors,key=lambda r:(errors[r],r)))
    def test_percentile_ties(self):
        values=[F(0),F(1),F(2),F(3)]
        self.assertEqual(study.percentile(values,F(1,2)),F(3,2))
        self.assertEqual(audit.q(values,F(1,2)),F(3,2))
    def test_pinned_archive(self):study.pin()

if __name__=='__main__':unittest.main()
