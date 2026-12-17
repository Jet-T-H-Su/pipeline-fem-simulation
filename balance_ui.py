import streamlit as st
import numpy as np
import plotly.graph_objects as go
from balance import fit, mass, inventory_rate, forward
from solver import ATM, UNIT, RHO_N

def render():
    st.title("兩端量測與參數反算")
    st.caption("教學用合成範例 ｜ 同一時段平均值、正向流動、無其他注入。不可用於現場警報或判定洩漏。")
    with st.sidebar:
        st.subheader("管線與氣體")
        L=1000*st.number_input("長度 km",0.01,2000.,17.)
        D=st.number_input("有效內徑 m",.01,3.,.6096,format="%.4f")
        st.caption("預設以 24 吋近似內徑，實際請扣除壁厚。")
        unit=st.radio("兩端流量單位",["Nm³/h","m³/h","kg/s"],horizontal=True)
        st.caption("切換單位會載入該單位的範例，請重新輸入讀值。")
        st.caption("Nm³ 為 0°C、101325 Pa、Zₙ=1。m³ 為工況體積。沿用 R=500 J/(kg·K)，固定組成。")
        err=st.number_input("各表假設誤差界 ±% 讀值",0.,20.,.5)
        hours=st.number_input("統計時段 h",.01,720.,1.)
        dp=st.number_input("時段末減初的全線平均壓力變化 kPa",value=0.)
        branch=st.number_input("已知支線及其他取氣合計 Nm³/h",min_value=0.,value=0.)
        st.caption("平均壓力變化是時間差，並非入口減出口。填 0 代表假設管存不變。")
    vals=[]
    for i,col in enumerate(st.columns(2)):
        label=["入口","出口"][i]
        with col:
            st.subheader(label)
            p=st.number_input(label+"表壓 kgf/cm²",0.,200.,[45.,43.][i])*UNIT+ATM
            q=st.number_input(label+"流量 "+unit,.001,1e9,{"Nm³/h":[250000.,248000.],"m³/h":[5400.,5600.],"kg/s":[51.5,51.1]}[unit][i],format="%.3f",key=label+unit)
            t=st.number_input(label+"溫度 °C",-60.,100.,19.)+273.15
            z=st.number_input(label+"壓縮因子 Z",.3,1.5,.9,format="%.4f")
            m=mass(q,unit,p,t,z)
            vals.append((p,m,t,z))
            st.caption(f"換算質量流率 {m:.5f} kg/s")
    (pi,a,ti,zi),(po,b,to,zo)=vals
    T,Z=(ti+to)/2,(zi+zo)/2
    st.subheader("1　質量平衡")
    k=3600/RHO_N
    raw=(a-b)*k
    pack=inventory_rate(L,D,T,Z,dp*1000,hours)*k
    residual=raw-pack-branch
    bound=(a+b)*err*k/100
    st.caption("以下均為等效 Nm³/h。未解釋差額＝進出差－管存增加率－其他取氣。")
    for c,name,v in zip(st.columns(4),["進出差","管存增加率","未解釋差額","兩表誤差界 ±"],[raw,pack,residual,bound]):
        c.metric(name,f"{v:,.1f}")
    st.info(("差額在兩表假設誤差界內。" if abs(residual)<=bound else
             "仍有未解釋的淨流出。" if residual>0 else "呈現淨流入，請核對管存釋放、注入及時間同步。")+
            " 僅計兩表讀值誤差，未含壓溫、組成、支線與管存的不確定度。這不是洩漏判定。")
    st.subheader("2　壓降反算")
    if dp or branch:
        st.warning("有管存變化或其他取氣時，沿線流量未知。下方僅為穩態敏感度比較，不宜採作實際校正值。")
    opts=["全線採兩端平均質量流率"]
    if a>b:
        opts+=["假設全部進出差集中於一處"]
    model=st.radio("沿線流量假設",opts)
    split=None
    if model==opts[0]:
        st.caption("將差額視為待查的量測偏差，兩端等權平均。此情境不會同時符合兩筆不同的流量讀值。")
    else:
        split=st.slider("假設取氣位置（全長 %）",1,99,50)/100
        st.caption("假設穩態且無其他取氣。採原始進出差，不套用上方管存或支線修正。位置由你指定。")
    mode=st.selectbox("待估參數",["等效摩擦係數（高差歸零）","固定高差，估 Darcy 摩擦係數","固定 Darcy 摩擦係數，估等效高差"])
    dz,f=0.,None
    if mode.startswith("固定高差"):
        dz=st.number_input("出口減入口高程 m",-3000.,3000.,0.)
    if mode.startswith("固定 Darcy"):
        dz=None
        f=st.number_input("Darcy f",.00001,.5,.012,format="%.6f",step=.001)
    args=pi,po,L,D,T,Z,a,b
    try:
        ff,h=fit(*args,split,dz,f)
    except ValueError as exc:
        st.error(str(exc))
        return
    left,right=st.columns(2)
    left.metric("Darcy f（含等效影響）",f"{ff:.6f}")
    right.metric("出口減入口高差 m",f"{h:+.2f}")
    st.caption("等溫、定 Z、均勻坡度，以兩端平均 T、Z 代表全線。等效值可吸收未建模損失，高差無法還原沿線地形。")
    hs=np.linspace(max(-3000,h-150),min(3000,h+150),121)
    fig=go.Figure()
    rows=["split_percent,dz_m,darcy_f"]
    for s in ([None,.1,.5,.9] if a>b else [None]):
        fs=[fit(*args,s,v)[0] for v in hs]
        fig.add_scatter(x=hs,y=fs,name="平均流量" if s is None else f"取氣在 {s:.0%}",mode="lines")
        rows.extend(f"{'' if s is None else 100*s},{v},{u}" for v,u in zip(hs,fs))
    fig.add_scatter(x=[h],y=[ff],name="目前選擇",mode="markers",marker_size=12)
    fig.update_layout(title="符合相同端點壓力的參數組合",xaxis_title="高差（m）",yaxis_title="Darcy f",legend_orientation="h")
    st.plotly_chart(fig)
    st.caption("沿曲線各點都符合端點壓力。f ≤ 0 不符合耗散摩擦假設。取氣曲線僅為位置敏感度示例。")
    st.download_button("下載參數組合 CSV","\n".join(rows),"parameter_pairs.csv","text/csv")
    if ff<=0:
        st.error("反算 f 非正，請檢查流向、高差或是否存在增壓設備。")
        return
    x,y=forward(pi,L,D,T,Z,ff,h,a,b,split)
    if np.min(y)<=0:
        st.error("壓力平方非正，無法回代。")
        return
    pg=(np.sqrt(y)-ATM)/UNIT
    st.subheader("3　原 P1 FEM 回代")
    fig=go.Figure(go.Scatter(x=x/1000,y=pg,name="推估壓力"))
    fig.add_scatter(x=[0,L/1000],y=[(pi-ATM)/UNIT,(po-ATM)/UNIT],mode="markers",name="輸入端點")
    fig.update_layout(xaxis_title="距入口（km）",yaxis_title="表壓（kgf/cm²）",legend_orientation="h")
    st.plotly_chart(fig)
    st.caption(f"出口回代誤差 {np.sqrt(y[-1])-po:.3g} Pa。這是數值一致性檢查，出口已參與反算，不能當成獨立驗證。")
