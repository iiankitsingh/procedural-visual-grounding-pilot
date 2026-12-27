import unittest
from collections import Counter
import numpy as np
import study as s

class Controls(unittest.TestCase):
    def test_exhaustive_fold_coverage(self):
        withheld=Counter()
        for fold in range(3):
            allowed=s.permitted(fold)
            self.assertEqual(len(allowed),12)
            self.assertEqual(Counter(c for c,_ in allowed),{c:2 for c in range(6)})
            self.assertEqual(Counter(k for _,k in allowed),{k:4 for k in range(3)})
            withheld.update(set(s.PAIRS)-set(allowed))
        self.assertEqual(withheld,{p:1 for p in s.PAIRS})

    def test_training_excludes_all_withheld_objects(self):
        for fold in range(3):
            allowed=set(s.permitted(fold))
            for pair in allowed:
                for rep in range(12):
                    self.assertEqual(len(set(s.train_pairs(fold,pair,rep))),4)
                    self.assertLessEqual(set(s.train_pairs(fold,pair,rep)),allowed)

    def test_matched_layouts_and_rivals(self):
        for fold in range(3):
            for pair in set(s.PAIRS)-set(s.permitted(fold)):
                held,known=s.test_pairs(fold,pair,0)
                for shift in (False,True):
                    a,ma=s.render(2,fold,pair,0,held,shift)
                    b,mb=s.render(2,fold,pair,0,known,shift)
                    self.assertTrue(all(np.array_equal(x,y) for x,y in zip(ma,mb)))
                    self.assertTrue(np.array_equal(a[~(ma[0]|ma[1])],b[~(ma[0]|ma[1])]))
                    self.assertTrue(held[0] not in s.permitted(fold) and set(known)<=set(s.permitted(fold)))

    def test_candidate_extraction(self):
        pair=(0,1);pairs=s.train_pairs(0,pair,0)
        for shifted in (False,True):
            rgb,masks=s.render(1,0,pair,0,pairs,shifted)
            cs=s.candidates(rgb)
            self.assertEqual(len(cs),4)
            self.assertEqual(sorted(sum(int(m[y,x]) for m in masks) for (x,y),_ in cs),[1]*4)
            self.assertTrue(all(f.shape==(1027,) for _,f in cs))

    def test_additive_recovers_known_synthetic_factorization(self):
        allowed=s.permitted(0)
        xs=[];labels=[]
        for c,k in allowed:
            xs.append(np.r_[np.eye(6)[c,:3],np.eye(3)[k],np.zeros(1021)])
            labels.append((c,k))
        _,_,coef,joint=s.fit(xs,labels)
        for c,k in s.PAIRS:
            np.testing.assert_allclose(s.design((c,k))@coef,
                np.r_[np.eye(6)[c,:3],np.eye(3)[k],np.zeros(1021)],atol=1e-12)
            self.assertEqual((c,k) in joint,(c,k) in allowed)

if __name__=="__main__":unittest.main()
