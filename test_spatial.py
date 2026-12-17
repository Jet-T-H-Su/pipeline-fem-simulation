import unittest
from dataclasses import replace
import numpy as np
from solver import calculate
from verify import cases
from spatial_view import mapped_data,csv_text

class TestSpatial(unittest.TestCase):
    def test_route_and_pressure_mapping(self):
        for case in cases().values():
            for L,dz in [(17000,0),(12000,300),(25000,-500)]:
                c=replace(case,pipe=replace(case.pipe,length=L,elevation=dz))
                r=calculate(c)
                s,X,Y,z,p,b=mapped_data(r.x,r.p_gauge,c.pipe,extra=[.4*L,.6*L])
                np.testing.assert_allclose(np.linalg.norm(np.diff(np.c_[X*1000,Y*1000,z],axis=0),axis=1).sum(),L)
                np.testing.assert_allclose(np.interp(r.x,s,p),r.p_gauge)
                self.assertAlmostEqual(z[-1],dz)
                self.assertIn('station_km',csv_text((s,X,Y,z,p,b)))
    def test_baseline(self):
        c=list(cases().values())[1]
        r=calculate(c); b=calculate(replace(c,leak_flow=0))
        s,X,Y,z,p,normal=mapped_data(r.x,r.p_gauge,c.pipe,(b.x,b.p_gauge))
        self.assertAlmostEqual(p[-1]-normal[-1],r.p_gauge[-1]-b.p_gauge[-1])
        self.assertIn('delta_gauge',csv_text((s,X,Y,z,p,normal)))

if __name__=='__main__': unittest.main(verbosity=2)
