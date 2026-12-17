"""Independent P1 FEM core; SI units internally."""
import numpy as np

G=9.80665
UNIT=98066.5
ATM=101325.0
R=500.0  # illustrative gas-specific constant, J/(kg K)
RHO_N=101325/(R*273.15) # ideal gas at 0 C, 1 atm

def solve(pin, L, D, T, Z, f, dz, q, leak_x, leak_q, n):
    x=np.linspace(0,L,n+1)
    if leak_q>0:
        j=np.argmin(abs(x-leak_x))
        if 0<j<len(x)-1 and abs(x[j]-leak_x)<1e-10*L: x[j]=leak_x
        else: x=np.unique(np.r_[x,leak_x])
    h=np.diff(x); mid=(x[1:]+x[:-1])/2
    m=(q-leak_q*(mid>=leak_x))*RHO_N/3600
    A=np.pi*D**2/4; C=Z*R*T
    b=2*G*dz/(L*C)
    # y=p_abs^2; z=exp(b*x)*y; z'=-exp(b*x)*f*C*m*abs(m)/(D*A^2)
    # P1 least-squares weak form: integral z' w' = integral F w'
    # scaled unknown z/pin^2 for conditioning
    a=b*h/2
    fac=np.ones_like(a); mask=np.abs(a)>1e-10; fac[mask]=np.sinh(a[mask])/a[mask]
    F=-np.exp(b*mid)*fac*f*C*m*np.abs(m)/(D*A*A*pin**2)
    # Assemble tridiagonal stiffness and load; eliminate inlet DOF.
    diag=np.zeros(len(x)); off=-1/h; rhs=np.zeros(len(x))
    diag[:-1]+=1/h; diag[1:]+=1/h
    rhs[:-1]-=F; rhs[1:]+=F
    rhs[1]-=off[0] # z(0)=1
    d=diag[1:].copy(); r=rhs[1:].copy(); o=off[1:]
    for i in range(1,len(d)):
        t=o[i-1]/d[i-1]; d[i]-=t*o[i-1]; r[i]-=t*r[i-1]
    u=np.empty(len(d)); u[-1]=r[-1]/d[-1]
    for i in range(len(d)-2,-1,-1): u[i]=(r[i]-o[i]*u[i+1])/d[i]
    y=np.r_[1.,u]*np.exp(-b*x)*pin**2
    return x,y

from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Pipeline:
    length: float = 17000.
    diameter: float = .6096
    temperature: float = 292.15
    z: float = .9
    friction: float = .012
    elevation: float = 0.
    elements: int = 100

@dataclass(frozen=True)
class Measurements:
    inlet_gauge: float
    outlet_gauge: float
    inlet_flow: float
    outlet_flow: float | None = None
    outlet_temperature_c: float | None = None

@dataclass(frozen=True)
class Case:
    pipe: Pipeline
    measurements: Measurements
    leak_x: float = 8500.
    leak_flow: float = 0.
    mode: str = 'flow'

@dataclass
class Result:
    x: np.ndarray
    p_abs: np.ndarray
    p_gauge: np.ndarray
    inlet_flow: float
    outlet_flow: float

def calculate(case):
    p,o=case.pipe,case.measurements
    L,D,T,Z,f,dz,n=p.length,p.diameter,p.temperature,p.z,p.friction,p.elevation,p.elements
    lq,lx=case.leak_flow,case.leak_x
    vals=[L,D,T,Z,f,dz,o.inlet_gauge,o.outlet_gauge,o.inlet_flow,lq,lx]
    vals += [v for v in (o.outlet_flow,o.outlet_temperature_c) if v is not None]
    if not all(math.isfinite(v) for v in vals): raise ValueError('輸入必須為有限數值。')
    if min(L,D,T,Z,f)<=0 or not isinstance(n,int) or not 1<=n<=10000: raise ValueError('物性或元素數不合法。')
    if min(o.inlet_gauge,o.outlet_gauge,o.inlet_flow,lq)<0 or (o.outlet_flow is not None and o.outlet_flow<0): raise ValueError('表壓或流量不可為負。')
    if lq and not 0<lx<L: raise ValueError('洩漏位置必須在管線內部。')
    pin=o.inlet_gauge*UNIT+ATM
    def run(q): return solve(pin,L,D,T,Z,f,dz,q,lx,lq,n)
    if case.mode=='flow':
        q=o.inlet_flow
        if q<lq: raise ValueError('洩漏量不可大於入口流量。')
    elif case.mode=='pressure':
        target=(o.outlet_gauge*UNIT+ATM)**2
        lo=lq; hi=max(o.inlet_flow,lo+1000.,1000.)
        if run(lo)[1][-1]<target*(1-1e-12): raise ValueError('指定出口壓力無正向流量解。')
        for _ in range(60):
            if run(hi)[1][-1]<=target: break
            hi*=2
        else: raise ValueError('找不到流量解。')
        for _ in range(55):
            mid=(lo+hi)/2
            if run(mid)[1][-1]>target: lo=mid
            else: hi=mid
        q=(lo+hi)/2
    else: raise ValueError('未知求解模式。')
    x,y=run(q)
    if not np.all(np.isfinite(y)) or np.any(y<=0): raise ValueError('參數導致非正或非有限壓力平方。')
    return Result(x,np.sqrt(y),(np.sqrt(y)-ATM)/UNIT,q,q-lq)

def exact_pressure(case, x, q):
    """Independent piecewise solution, with stable expm1 for small slope."""
    p,o=case.pipe,case.measurements
    C=p.z*R*p.temperature
    A=np.pi*p.diameter**2/4
    b=2*G*p.elevation/(p.length*C)
    x=np.asarray(x)
    def advance(y,d,flow):
        m=flow*RHO_N/3600
        a=p.friction*C*m*abs(m)/(p.diameter*A*A)
        integral=d if b==0 else -np.expm1(-b*d)/b
        return y*np.exp(-b*d)-a*integral
    y0=(o.inlet_gauge*UNIT+ATM)**2
    ell=case.leak_x if case.leak_flow else p.length
    y=advance(y0,np.minimum(x,ell),q)
    y=advance(y,np.maximum(x-ell,0),q-case.leak_flow)
    return np.sqrt(y)
