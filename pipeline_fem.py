"""Steady isothermal gas pipeline: P1 finite elements, Streamlit GUI."""
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from chart_windows import show_chart_windows
from spatial_view import show_spatial

from solver import solve, G, UNIT, ATM, calculate, Pipeline, Measurements, Case
import json
from pathlib import Path

def style_chart(fig, length_km, y_label):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=78, r=26, t=46, b=60),
        legend=dict(orientation="h", x=0, y=1.03, yanchor="bottom"),
        dragmode="zoom",
        hovermode="x",
        xaxis=dict(title="距入口（km）", range=[-0.02 * length_km, 1.03 * length_km],
                   showgrid=False, zeroline=False),
        yaxis=dict(title=y_label, gridcolor="#e8edf2", zeroline=False),
    )


def show_charts(x, p, length, outlet_pressure, inlet_flow, leak_x, leak_flow, baseline):
    length_km = length / 1000
    leak_km = leak_x / 1000

    pressure = go.Figure()
    pressure_hover = "距入口 %{x:.2f} km<br>表壓 %{y:.3f} kgf/cm²"
    if baseline is not None:
        baseline_x, baseline_p = baseline
        at_nodes = np.interp(x, baseline_x, baseline_p)
        pressure_hover += "<br>無洩漏表壓 %{customdata[0]:.3f}<br>表壓差（有－無）%{customdata[1]:+.3f} kgf/cm²"
        pressure.add_trace(go.Scatter(
            x=x / 1000, y=p, name="FEM（有洩漏）", mode="lines+markers",
            line=dict(color="#006bc2", width=2), marker=dict(size=4),
            customdata=np.column_stack((at_nodes, p - at_nodes)),
            hovertemplate=pressure_hover,
        ))
        pressure.add_trace(go.Scatter(
            x=baseline_x / 1000, y=baseline_p, name="無洩漏（同入口流量）",
            mode="lines", line=dict(color="#677785", dash="dash", width=2),
            hovertemplate="表壓 %{y:.3f} kgf/cm²",
        ))
    else:
        pressure.add_trace(go.Scatter(
            x=x / 1000, y=p, name="FEM", mode="lines+markers",
            line=dict(color="#006bc2", width=2), marker=dict(size=4),
            hovertemplate=pressure_hover,
        ))
    pressure.add_trace(go.Scatter(
        x=[length_km], y=[outlet_pressure], name="出口參考表壓", mode="markers",
        marker=dict(color="#20242a", symbol="x", size=9),
        hovertemplate="表壓 %{y:.3f} kgf/cm²",
    ))

    flow = go.Figure()
    positions = [0, length_km]
    rates = [inlet_flow, inlet_flow]
    if leak_flow:
        positions = [0, leak_km, leak_km, length_km]
        rates = [inlet_flow, inlet_flow, inlet_flow - leak_flow, inlet_flow - leak_flow]
    flow.add_trace(go.Scatter(
        x=positions, y=rates, name="標準體積流量", mode="lines+markers",
        line=dict(color="#006bc2", width=2), marker=dict(size=4),
        hovertemplate="流量 %{y:,.0f} Nm³/h",
    ))
    flow.update_yaxes(tickformat=",d")
    if not leak_flow:
        padding = max(1.0, abs(inlet_flow) * 0.01)
        flow.update_yaxes(range=[inlet_flow - padding, inlet_flow + padding])

    for figure, unit in ((pressure, "表壓（kgf/cm²）"), (flow, "標準體積流量（Nm³/h）")):
        style_chart(figure, length_km, unit)
        if leak_flow:
            figure.add_vline(x=leak_km, line_dash="dot", line_color="#ad4b28",
                             annotation_text="洩漏位置", annotation_position="top right")
    show_chart_windows(pressure, flow)


def main():
    st.set_page_config(page_title='Pipeline FEM',layout='wide', initial_sidebar_state='expanded')
    if st.sidebar.radio("工作模式", ["兩端量測與參數反算", "原版正向 FEM"]) == "兩端量測與參數反算":
        from balance_ui import render
        return render()
    st.title('長途天然氣管線壓力分佈 FEM 模擬')
    st.caption('合成案例專用教學工具；一維、穩態、等溫、定摩擦係數；P1 有限元素；壓力輸入為表壓。')
    with st.sidebar:
        preset=st.selectbox('案例（全部為合成資料）',['自訂','正常運作','單點洩漏'])
        data=json.loads(Path(__file__).with_name('cases.json').read_text(encoding='utf-8'))
        example=data.get(preset,data['正常運作'])
        if preset=='自訂':
            example['measurements']['outlet_gauge']=43.
        st.caption('選擇案例會載入預設值；可再修改。')
        st.header('模擬參數')
        mode=st.radio('求解模式',['指定入口壓力與流量','指定出入口壓力（反算流量）'])
        pi=st.number_input('入口表壓 kgf/cm²',0.1,150.,example['measurements']['inlet_gauge'],key='pi_'+preset)
        po=st.number_input('出口表壓 kgf/cm²（第一模式僅供比較）',0.,150.,example['measurements']['outlet_gauge'],key='po_'+preset)
        D=st.number_input('內徑 inch（非公稱直徑）',1.,60.,24.)*.0254
        L=st.number_input('長度 km',0.1,300.,17.)*1000
        q=st.number_input('入口流量 Nm³/h（第二模式僅供比較）',0.,10000000.,example['measurements']['inlet_flow'],step=1000.,key='q_'+preset)
        qo_enabled=st.checkbox('輸入出口流量觀測',value=preset!='自訂',key='qo_enabled_'+preset)
        qo=st.number_input('出口流量觀測 Nm³/h',0.,10000000.,example['measurements']['outlet_flow'],step=1000.,key='qo_'+preset) if qo_enabled else None
        tout=st.number_input('出口溫度觀測 °C',-30.,80.,19.)
        dz=st.number_input('出口減入口高程 m',-2000.,2000.,0.)
        leak=st.checkbox('啟用洩漏',value=example['leak_flow']>0,key='leak_'+preset)
        lx=st.slider('洩漏位置 km',0.,float(L/1000),float(example['leak_x']/1000) if example['leak_x']<L else float(L/2000),key='lx_'+preset) *1000
        lq=st.number_input('洩漏量 Nm³/h',0.,10000000.,example['leak_flow'] or 5000.,step=1000.,key='lq_'+preset) if leak else 0.
        T=st.number_input('溫度 °C',-30.,80.,19.)+273.15
        Z=st.number_input('壓縮因子 Z',0.3,1.3,.9)
        f=st.number_input('Darcy 摩擦係數',.001,.1,.012,format='%.4f')
        n=st.slider('元素數（洩漏點可能增加一個元素）',10,500,100)
    try:
        pipe=Pipeline(L,D,T,Z,f,dz,n)
        obs=Measurements(pi,po,q,qo,tout)
        scenario=Case(pipe,obs,lx,lq,'pressure' if mode.startswith('指定出入口') else 'flow')
        result=calculate(scenario)
    except ValueError as exc:
        st.error(str(exc)); return
    x,p,q=result.x,result.p_gauge,result.inlet_flow
    def run(qv,loss=lq): return solve(pi*UNIT+ATM,L,D,T,Z,f,dz,qv,lx,loss,n)
    if qo is not None:
        st.write(f'出口流量殘差（計算－觀測）：{q-lq-qo:+,.1f} Nm³/h')
    if abs(tout-(T-273.15))>0.5:
        st.warning('兩端溫度差異與等溫假設不一致；出口溫度只作觀測，不作求解邊界。')
    c1,c2,c3=st.columns(3)
    c1.metric('計算出口表壓 kgf/cm²',f'{p[-1]:.3f}')
    c2.metric('入口流量 Nm³/h',f'{q:,.0f}')
    c3.metric('出口流量 Nm³/h',f'{q-lq:,.0f}')
    baseline = None
    if lq:
        xx, yy = run(q, 0.)
        if np.all(yy > 0):
            baseline = (xx, (np.sqrt(yy) - ATM) / UNIT)
    show_charts(x, p, L, po, q, lx, lq, baseline)
    show_spatial(x, p, pipe, baseline, lx, lq)
    st.write(f'出口壓力與輸入參考值差異：{p[-1]-po:+.3f} kgf/cm²；實際元素數：{len(x)-1}')
    st.download_button('下載 FEM 節點結果 CSV', 'distance_km,gauge_pressure_kgf_cm2\n'+'\n'.join(f'{a/1000:.8g},{v:.8g}' for a,v in zip(x,p)), 'pipeline_results.csv','text/csv')
    st.caption('教學模型：忽略軸向慣性、局部損失及溫度變化；高程線性變化；洩漏量外部指定。不得用於實際運轉或安全判斷。')

if __name__=='__main__': main()
