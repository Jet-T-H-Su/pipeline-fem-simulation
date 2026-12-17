"""Run reproducible case exports and numerical checks (no Streamlit required)."""
import csv,json,unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
from solver import *
ROOT=Path(__file__).resolve().parent
def cases():
    raw=json.loads((ROOT/'cases.json').read_text(encoding='utf-8'))
    return {k:Case(Pipeline(**v['pipe']),Measurements(**v['measurements']),v['leak_x'],v['leak_flow'],v['mode']) for k,v in raw.items()}

class TestSolver(unittest.TestCase):
    def test_exact(self):
        for name,c in cases().items():
            for dz in (0.,150.,-150.):
                for n in (10,100,250):
                    with self.subTest(name=name,dz=dz,n=n):
                        a=replace(c,pipe=replace(c.pipe,elevation=dz,elements=n))
                        r=calculate(a)
                        np.testing.assert_allclose(r.p_abs,exact_pressure(a,r.x,r.inlet_flow),rtol=0,atol=.001)
    def test_two_pressures(self):
        for name,c in cases().items():
            with self.subTest(name=name):
                r=calculate(replace(c,mode='pressure',measurements=replace(c.measurements,inlet_flow=1000.)))
                self.assertAlmostEqual(r.inlet_flow,c.measurements.inlet_flow,places=3)
                self.assertAlmostEqual(r.p_gauge[-1],c.measurements.outlet_gauge,places=8)
    def test_interface(self):
        c=cases()['單點洩漏']; r=calculate(c)
        self.assertEqual(np.count_nonzero(r.x==c.leak_x),1)
        self.assertEqual(r.inlet_flow-r.outlet_flow,c.leak_flow)
        self.assertEqual(len(r.x)-1,c.pipe.elements+1)
    def test_invalid(self):
        c=cases()['單點洩漏']
        for a in (replace(c,leak_x=0.),replace(c,leak_flow=300000.),replace(c,pipe=replace(c.pipe,diameter=0.)),replace(c,measurements=replace(c.measurements,inlet_gauge=float('nan')))):
            with self.assertRaises(ValueError): calculate(a)
    def test_zero_flow(self):
        c=cases()['正常運作']
        r=calculate(replace(c,measurements=replace(c.measurements,inlet_flow=0.)))
        np.testing.assert_allclose(r.p_gauge,45.,atol=1e-8)

def export():
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    summary=[]
    for i,(name,c) in enumerate(cases().items()):
        r=calculate(c); exact=exact_pressure(c,r.x,r.inlet_flow)
        qback=calculate(replace(c,mode='pressure')).inlet_flow
        with (out/f'case_{i+1}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['distance_m','gauge_pressure_kgf_cm2','absolute_pressure_Pa','exact_pressure_Pa','flow_left_Nm3_h','flow_right_Nm3_h'])
            for x,g,p,e in zip(r.x,r.p_gauge,r.p_abs,exact):
                ql=r.inlet_flow if x<=c.leak_x else r.outlet_flow
                qr=r.inlet_flow if x<c.leak_x else r.outlet_flow
                w.writerow([x,g,p,e,ql,qr])
        summary.append(dict(case=name,outlet_gauge=float(r.p_gauge[-1]),inlet_flow=r.inlet_flow,outlet_flow=r.outlet_flow,leak_flow=c.leak_flow,elements=len(r.x)-1,max_node_error_Pa=float(max(abs(r.p_abs-exact))),pressure_residual_kgf_cm2=float(r.p_gauge[-1]-c.measurements.outlet_gauge),inverse_flow_Nm3_h=qback))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TestSolver)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(): raise SystemExit(1)
    export()
