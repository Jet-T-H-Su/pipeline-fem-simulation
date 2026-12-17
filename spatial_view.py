"""Map exactly the current 1D FEM result to a demonstration local route."""
import numpy as np

CONTROL=np.array([[0,0],[2,.15],[3.7,1.1],[5.5,1.05],[7.1,2.4],[9.2,2.35],[10.8,1.4],[12.7,2.2],[14.5,2.1]],float)

def mapped_data(x,p,pipe,baseline=None,extra=()):
    length=float(pipe.length)
    # Account for linear model elevation in 3D arc length.
    dz=float(pipe.elevation)
    if abs(dz)>=length:
        raise ValueError('示意圖要求高程差絕對值小於管長。')
    horizontal=np.sqrt(length*length-dz*dz)
    ctrl=CONTROL*horizontal/np.linalg.norm(np.diff(CONTROL,axis=0),axis=1).sum()/1000
    h=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctrl,axis=0),axis=1))]
    station=h/h[-1]*length
    s=np.unique(np.r_[np.linspace(0,length,401),x,station,extra])
    if np.any(s<0) or np.any(s>length+1e-8):
        raise ValueError('圖資里程超出管長。')
    X,Y=(np.interp(s,station,ctrl[:,i]) for i in range(2))
    z=s/length*dz
    pressure=np.interp(s,x,p)
    normal=None if baseline is None else np.interp(s,*baseline)
    return s,X,Y,z,pressure,normal

def figures(data, band=None, leak_x=None):
    import plotly.graph_objects as go
    s,X,Y,z,p,normal=data
    sk=s/1000
    custom=np.column_stack((sk,p,z))
    fig=go.Figure(go.Scatter3d(x=X,y=Y,z=z,mode='lines+markers',
        line=dict(color=p,colorscale='Viridis',width=8,showscale=True,colorbar=dict(title='表壓 kgf/cm²')),
        marker=dict(size=2,color=p,colorscale='Viridis',showscale=False),
        customdata=custom,hovertemplate='里程 %{customdata[0]:.3f} km<br>表壓 %{customdata[1]:.4f} kgf/cm²<br>高程 %{customdata[2]:.1f} m<extra></extra>',
        name='FEM 壓力'))
    fig.update_layout(template='plotly_white',height=570,margin=dict(l=0,r=0,t=30,b=0),
        scene=dict(xaxis_title='局部東向 km',yaxis_title='局部北向 km',zaxis_title='模型高程 m',aspectmode='manual',aspectratio=dict(x=3,y=1.2,z=.7)))
    route=go.Figure(go.Scatter(x=X,y=Y,mode='lines',name='示範管線',line=dict(color='#164e63',width=4),
        customdata=custom,hovertemplate='里程 %{customdata[0]:.3f} km<br>表壓 %{customdata[1]:.4f}<extra></extra>'))
    if band is not None:
        lo,hi=band
        mask=(s>=lo-1e-8)&(s<=hi+1e-8)
        route.add_trace(go.Scatter(x=X[mask],y=Y[mask],mode='lines',line=dict(color='#d97706',width=9),name='人工指定示意區域'))
    if leak_x is not None:
        route.add_trace(go.Scatter(x=[np.interp(leak_x,s,X)],y=[np.interp(leak_x,s,Y)],mode='markers',marker=dict(symbol='x',size=12,color='black'),name='預先設定情境點'))
    route.update_layout(template='plotly_white',height=410,xaxis_title='局部東向 km',yaxis_title='局部北向 km',legend=dict(orientation='h'))
    route.update_yaxes(scaleanchor='x',scaleratio=1)
    diff=None
    if normal is not None:
        diff=go.Figure(go.Scatter(x=sk,y=p-normal,mode='lines',name='有洩漏 − 無洩漏',line=dict(color='#164e63',width=2)))
        if band is not None: diff.add_vrect(x0=band[0]/1000,x1=band[1]/1000,fillcolor='orange',opacity=.18,line_width=0)
        if leak_x is not None: diff.add_vline(x=leak_x/1000,line_dash='dash')
        diff.update_layout(template='plotly_white',height=330,xaxis_title='里程 km',yaxis_title='表壓差 kgf/cm²')
    return fig,route,diff

def csv_text(data):
    s,X,Y,z,p,normal=data
    names='station_km,local_east_km,local_north_km,elevation_m,gauge_pressure_kgf_cm2'
    columns=[s/1000,X,Y,z,p]
    if normal is not None:
        columns.extend([normal,p-normal]); names+=',baseline_gauge_kgf_cm2,delta_gauge_kgf_cm2'
    return names+'\n'+'\n'.join(','.join(f'{v:.12g}' for v in row) for row in zip(*columns))

def show_spatial(x,p,pipe,baseline,leak_x,leak_flow):
    import streamlit as st
    st.header('管線空間視覺化')
    st.caption('虛構局部座標；非實際 GIS、非三維 CFD。圖表共用本次 FEM 結果，非重新求解。')
    use_band=st.checkbox('顯示人工指定候選區域示意',value=False)
    band=None
    if use_band:
        lo,hi=st.slider('示意區域（管長百分比）',0,100,(41,59))
        band=(lo*pipe.length/100,hi*pipe.length/100)
        st.warning('此區域由使用者指定，並非量測推估、逆問題答案或信賴區間。')
    extra=list(band or ())
    if leak_flow: extra.append(leak_x)
    try:
        data=mapped_data(x,p,pipe,baseline,extra)
    except ValueError as exc:
        st.warning(str(exc));return
    fig,route,diff=figures(data,band,leak_x if leak_flow else None)
    t1,t2=st.tabs(['3D 壓力分布','管線與候選區域示意'])
    with t1:
        st.plotly_chart(fig,use_container_width=True,key='spatial_pressure')
        st.caption('滑鼠旋轉、縮放；顏色代表表壓，Z 軸代表模型高程（顯示比例非等比例）。')
    with t2:
        st.plotly_chart(route,use_container_width=True,key='spatial_route')
        if diff is not None:
            st.plotly_chart(diff,use_container_width=True,key='spatial_delta')
            st.caption('正向情境壓差，不是洩漏定位指標。')
    st.download_button('下載空間映射 CSV',csv_text(data),'mapped_pressure.csv','text/csv')
