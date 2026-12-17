"""Endpoint inverse model, SI units, positive flow, uniform slope."""
from math import pi, exp, expm1
from solver import R, G, ATM, RHO_N, solve

def mass(q, unit, p, t, z):
    return q * {"Nm³/h": RHO_N/3600, "m³/h": p/(z*R*t*3600), "kg/s":1}[unit]

def inventory_rate(length,d,t,z,delta_pa,hours):
    return length*pi*d*d/4*delta_pa/(z*R*t*hours*3600)

def fit(pin,pout,L,D,T,Z,m1,m2,split,dz=None,f=None):
    """Use split=None for constant mean flux, otherwise split is a fraction."""
    if min(pin,pout,L,D,T,Z,m1,m2)<=0 or (dz is None)==(f is None):
        raise ValueError("需正壓、正向流動，並固定一個參數")
    if split is None:
        m1=m2=(m1+m2)/2
        split=.5
    if not 0<split<1:
        raise ValueError("分界須在管段內")
    C=Z*R*T
    scale=C*L/(D*(pi*D**2/4)**2)
    def friction(h):
        b=2*G*h/C
        def integral(a,w):
            return exp(b*a)*expm1(b*w)/b if b else w
        weight=m1*m1*integral(0,split)+m2*m2*integral(split,1-split)
        return (pin**2-exp(b)*pout**2)/(scale*weight)
    if dz is not None:
        return friction(dz),dz
    lo,hi=-3000.,3000.
    if not friction(lo)>=f>=friction(hi):
        raise ValueError("±3000 m 搜尋範圍內無解，請檢查內徑、壓力、流量與摩擦假設。")
    for _ in range(60):
        h=(lo+hi)/2
        if friction(h)>f:
            lo=h
        else:
            hi=h
    return f,(lo+hi)/2

def forward(pin,L,D,T,Z,f,h,m1,m2,split):
    if split is None:
        m1=m2=(m1+m2)/2
        split=.5
    if m2>m1:
        raise ValueError("原 FEM 不支援負洩漏量")
    return solve(pin,L,D,T,Z,f,h,m1*3600/RHO_N,L*split,(m1-m2)*3600/RHO_N,120)
