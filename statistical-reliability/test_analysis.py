import unittest
from collections import defaultdict
import numpy as np
from analyze import paired, design, iid_draws, strat_draws, simulate
class Tests(unittest.TestCase):
    def test_pair(self):
        rows=[dict(scene_id="x",method="a",hit="0",group="g"),dict(scene_id="x",method="b",hit="1",group="g")]
        self.assertEqual(paired(rows,"a","b",["group"])[0]["d"],1)
        with self.assertRaises(ValueError):paired(rows+rows[:1],"a","b",["group"])
        with self.assertRaises(ValueError):paired(rows[:1],"a","b",["group"])
        rows[1]["group"]="z"
        with self.assertRaises(ValueError):paired(rows,"a","b",["group"])
    def test_bootstrap_constant(self):
        rng=np.random.default_rng(7)
        np.testing.assert_array_equal(iid_draws([1,1],rng,20),1)
        np.testing.assert_array_equal(strat_draws({"a":[1,1],"b":[1,1]},rng,20),1)
    def test_strata_fixed(self):
        np.testing.assert_array_equal(strat_draws({"a":[1,1],"b":[-1,-1]},np.random.default_rng(1),20),0)
    def test_invalid_design(self):
        with self.assertRaises(ValueError):design([],"A")
    def test_simulation_replays(self):
        a=simulate(np.random.default_rng(3),replicates=20,clusters=10)
        b=simulate(np.random.default_rng(3),replicates=20,clusters=10)
        self.assertEqual(a,b)
        self.assertEqual(a[0]["theoretical_se_ratio"],1)
        self.assertAlmostEqual(a[-1]["theoretical_se_ratio"],np.sqrt(6))
if __name__=="__main__":unittest.main()
