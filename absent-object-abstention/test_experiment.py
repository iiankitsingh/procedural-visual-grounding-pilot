import os,pathlib,unittest,numpy as np
import experiment as e
e.load_source(pathlib.Path(os.environ['ABSTENTION_SOURCE']))
class Tests(unittest.TestCase):
    def test_counterfactual_integrity(self):
        b=e.layout('dev',0,0)
        for cond in e.CONDITIONS:
            present=e.render(b,cond,'present')
            for v in e.VARIANTS[1:]:
                absent=e.render(b,cond,v)
                self.assertEqual(present[2]['prompt'],absent[2]['prompt'])
                self.assertEqual([o for o in present[3]['objects'] if o['index']],[o for o in absent[3]['objects'] if o['index']])
                self.assertTrue(present[1].any())
                self.assertFalse(absent[1].any())
                self.assertEqual(absent[3]['present'],0)
    def test_predictor(self):
        rgb,_,p,_=e.render(e.layout('dev',0,0),'clean','present')
        a=e.evidence(rgb,p['prompt'])
        self.assertTrue(a['components']>0)
        self.assertTrue(0<=a['iou']<=1)
        self.assertEqual(a,e.evidence(rgb,p['prompt']))
    def test_rules(self):
        r={'components':0,'iou':-2.,'margin':-2.}
        self.assertTrue(e.accept(r,'always',{}));self.assertFalse(e.accept(r,'component',{}))
        r={'components':1,'iou':.7}
        self.assertTrue(e.accept(r,'iou_mixed',{'iou_mixed':.7}))
        self.assertFalse(e.accept(r,'iou_mixed',{'iou_mixed':.8}))
    def test_utility(self):
        self.assertEqual(e.utility([{'present':1,'hit':1}]+[{'present':0,'hit':0}]*3,[True,False,False,False]),1)
        self.assertEqual(e.utility([{'present':1,'hit':1}]+[{'present':0,'hit':0}]*3,[True]*4),.5)
if __name__=='__main__':unittest.main()
