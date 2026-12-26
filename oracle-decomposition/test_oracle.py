import unittest
from oracle import hierarchy,ranked,classify_rank,METHODS
class Test(unittest.TestCase):
    def test_hierarchy(self):
        self.assertEqual(hierarchy(1,1,1)[3],'hit')
        self.assertEqual(hierarchy(0,1,1)[3],'ranking')
        self.assertEqual(hierarchy(0,0,1)[3],'point')
        self.assertEqual(hierarchy(0,0,0)[3],'extraction')
    def test_impossible(self):
        with self.assertRaises(ValueError):hierarchy(1,0,0)
        with self.assertRaises(ValueError):hierarchy(0,1,0)
    def test_fallback(self):
        self.assertEqual(hierarchy(1,0,0,True,True),(1,1,1,'hit'))
        self.assertEqual(hierarchy(0,0,0,True,False),(0,0,0,'extraction'))
    def test_rank(self):
        cc=[dict(canonical_iou=.5,bank_iou=.3,pixels=9,point_hit=0),dict(canonical_iou=.4,bank_iou=.6,pixels=8,point_hit=1)]
        for m,l in zip(METHODS,['shape_score','hit']):
            self.assertEqual(classify_rank(cc,m,ranked(cc,m))['rank_loss'],l)
    def test_size_and_order_ties(self):
        cc=[dict(canonical_iou=.5,bank_iou=.5,pixels=9,point_hit=0),dict(canonical_iou=.5,bank_iou=.5,pixels=8,point_hit=1)]
        self.assertEqual(classify_rank(cc,METHODS[0],ranked(cc,METHODS[0]))['rank_loss'],'size_tie')
        cc[1]['pixels']=9
        self.assertEqual(classify_rank(cc,METHODS[0],ranked(cc,METHODS[0]))['rank_loss'],'stable_order_tie')
if __name__=='__main__':unittest.main()
