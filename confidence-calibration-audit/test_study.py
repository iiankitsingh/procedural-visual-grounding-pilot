import unittest
from fractions import Fraction as F
from study import bucket,fit,probability,compute_metrics,pbin,weight

def r(iou,margin,hit=0,components=1,present=0,condition='clean'):
    return {'iou':F(iou),'margin':F(margin),'hit':hit,'components':components,'present':present,'condition':condition}

class Controls(unittest.TestCase):
    def test_terminal_and_internal_edges(self):
        self.assertEqual(bucket(r('1','1'),'iou'),'5');self.assertEqual(bucket(r('0.5','0'),'iou'),'1');self.assertEqual(bucket(r('0','-.5'),'margin'),'1');self.assertEqual(bucket(r('0','1'),'margin'),'5')
    def test_no_component(self):
        self.assertEqual(bucket(r('-2','-2',components=0),'iou'),'no_component')
    def test_probability_empty_fallback(self):
        lookup=fit([r('.9','.1',hit=1),r('.9','.1',hit=0)])
        self.assertEqual(probability(lookup,r('0','-1'),'mixed','iou'),F(1,2));self.assertEqual(lookup['mixed','iou','0'][0],0)
    def test_smoothed_honest_constant(self):
        lookup=fit([r('.9','.1',hit=1),r('.9','.1',hit=1)])
        self.assertEqual(lookup['mixed','constant','constant'],(2,2,F(3,4)))
    def test_exact_brier_and_weighted(self):
        dev=[r('.9','.1',hit=1),r('.9','.1',hit=0)]
        rows=[r('.9','.1',hit=1,present=1)]+[r('.9','.1')]*3
        a,_=compute_metrics(rows,fit(dev),'mixed','constant',F(1,4));self.assertEqual(F(a[7]),F(1,4));self.assertEqual(F(a[6]),F(1,4))
        b,_=compute_metrics(rows,fit(dev),'mixed','constant',F(3,4));self.assertEqual(F(b[5]),F(3,4));self.assertEqual(F(b[6]),F(-1,4));self.assertEqual(F(b[7]),F(1,4))
    def test_clean_only_training(self):
        lookup=fit([r('.9','.1',hit=1),r('.9','.1',hit=0,condition='joint')]);self.assertEqual(lookup['clean','constant','constant'],(1,1,F(2,3)));self.assertEqual(lookup['mixed','constant','constant'],(2,1,F(1,2)))
    def test_probability_bin(self):
        self.assertEqual(pbin(F(1)),9);self.assertEqual(pbin(F(1,10)),1);self.assertEqual(pbin(F(0)),0)
    def test_weight(self):
        self.assertEqual(weight(r('.9','.1',present=1),F(3,4)),3);self.assertEqual(weight(r('.9','.1'),F(3,4)),F(1,3))

if __name__=='__main__':unittest.main()
