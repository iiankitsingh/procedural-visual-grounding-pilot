import unittest
from fractions import Fraction as F
from study import inside,exact_grid_count,float_grid_count

class TestGeometry(unittest.TestCase):
    def test_rectangle_edges(self):
        c=list(map(F,[2,2,4,4]))
        self.assertEqual(exact_grid_count("bbox",c,10,10,10),25)
        self.assertEqual(float_grid_count("bbox",list(map(float,c)),10,10,10),25)
    def test_clipped_boundary(self):
        c=list(map(F,[8,8,4,4]))
        self.assertEqual(exact_grid_count("bbox",c,10,10,10),9)
    def test_polygon_half_open(self):
        c=list(map(F,[2,2,6,2,6,6,2,6]))
        self.assertEqual(exact_grid_count("polygon",c,10,10,10),16)
        self.assertEqual(float_grid_count("polygon",list(map(float,c)),10,10,10),16)
    def test_concave_polygon_scan(self):
        c=list(map(F,[0,0,3,0,3,3,6,3,6,6,0,6]))
        for scale in (5,10,20):
            expected=sum(inside("polygon",c,F(x*10,scale),F(y*10,scale))
                         for x in range(scale+1) for y in range(scale+1))
            self.assertEqual(exact_grid_count("polygon",c,10,10,scale),expected)
            self.assertEqual(float_grid_count("polygon",list(map(float,c)),10,10,scale),expected)
    def test_thin_target(self):
        c=[F(11,10),F(11,10),F(1,10),F(1,10)]
        self.assertEqual(exact_grid_count("bbox",c,10,10,10),0)
        self.assertEqual(exact_grid_count("bbox",c,10,10,100),4)
    def test_fractional_boundary(self):
        c=[F("0.1"),F("0.2"),F("0.2"),F("0.1")]
        self.assertEqual(exact_grid_count("bbox",c,1,1,10),6)
if __name__=="__main__":
    unittest.main()
