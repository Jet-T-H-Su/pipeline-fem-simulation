"""Render two independently managed Plotly windows in the results area."""
from pathlib import Path

from plotly.io import to_html
import streamlit as st


def show_chart_windows(pressure, flow):
    template = Path(__file__).with_name("chart_windows.html").read_text(encoding="utf-8")
    options = {
        "full_html": False,
        "default_height": "100%",
        "config": {"displaylogo": False, "scrollZoom": False, "responsive": True},
    }
    pressure_chart = to_html(pressure, include_plotlyjs=True, div_id="pressure-plot", **options)
    flow_chart = to_html(flow, include_plotlyjs=False, div_id="flow-plot", **options)
    document = template.replace("<!-- FLOW_CHART -->", flow_chart)
    document = document.replace("<!-- PRESSURE_CHART -->", pressure_chart)
    st.iframe(document, height=860, alt="沿線壓力與流量圖表工作區")
