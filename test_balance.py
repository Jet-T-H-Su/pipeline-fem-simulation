from balance import *
from solver import UNIT
from streamlit.testing.v1 import AppTest
import math
p=45*UNIT+ATM
o=43*UNIT+ATM
L,D,T,Z=17000,.6096,292.15,.9
a,b=250000*RHO_N/3600,248000*RHO_N/3600
for h in [-75,0,80]:
    for s in [None,.1,.57,.9]:
        _,y=forward(p,L,D,T,Z,.012,h,a,b,s)
        args=p,math.sqrt(y[-1]),L,D,T,Z,a,b,s
        assert abs(fit(*args,dz=h)[0]-.012)<1e-9
        assert abs(fit(*args,f=.012)[1]-h)<1e-5
assert abs(mass(a*3600*Z*R*T/p,"m³/h",p,T,Z)-a)<1e-10
print([fit(p,o,L,D,T,Z,a,b,s,0) for s in [None,.1,.5,.9]],inventory_rate(L,D,T,Z,10000,1)*3600/RHO_N)
app=AppTest.from_file("pipeline_fem.py",default_timeout=15).run()
def check():
    assert not app.exception,app.exception
    print([x.value for x in app.metric])
check()
app.radio[0 if app.radio[0].label=="沿線流量假設" else 2].set_value("假設全部進出差集中於一處").run()
check()
for mode in app.selectbox[0].options[1:]:
    app.selectbox[0].select(mode).run()
    check()
app.number_input(key="出口Nm³/h").set_value(252000.).run()
check()
next(i for i in app.number_input if "平均壓力" in i.label).set_value(10.).run()
check()
for unit in ["m³/h","kg/s"]:
    next(i for i in app.radio if "單位" in i.label).set_value(unit).run()
    check()
next(i for i in app.radio if i.label=="工作模式").set_value("原版正向 FEM").run()
check()
