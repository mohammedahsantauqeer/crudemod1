"""
WTI Crude Oil Price Forecast & Risk Analytics Dashboard.

Usage: streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.data_loader import MODULE3_DIR, MODULE5_DIR
from utils.style import COLORS, inject_custom_css, render_status_indicator


st.set_page_config(page_title="WTI Crude Oil Forecast & Risk", page_icon="🛢️", layout="wide", initial_sidebar_state="expanded")
inject_custom_css()

with st.sidebar:
    st.markdown(
        f"""
    <div style="text-align:center;padding:20px 0 10px 0;">
        <div style="font-size:2rem;">🛢️</div>
        <div style="color:{COLORS['accent']};font-size:0.9rem;font-weight:600;letter-spacing:3px;margin-top:8px;">CRUDE OIL</div>
        <div style="color:{COLORS['text_secondary']};font-size:0.7rem;letter-spacing:2px;">FORECAST & RISK ANALYTICS</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(f'<div style="color:{COLORS["text_secondary"]};font-size:0.7rem;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px;">System Status</div>', unsafe_allow_html=True)
    render_status_indicator("Module 3 — Models", MODULE3_DIR.exists() and any(MODULE3_DIR.glob("*.csv")))
    render_status_indicator("Module 5 — Risk Engine", MODULE5_DIR.exists() and any(MODULE5_DIR.glob("*.csv")))
    st.markdown("---")
    st.markdown(
        f"""
    <div style="color:{COLORS['text_muted']};font-size:0.65rem;padding:10px 0;">
        Built for MSc Thesis<br>
        Mohammed Ahsan Tauqeer<br>
        Crude Oil Price Forecasting<br>
        & Risk Analytics
    </div>
    """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
<div style="text-align:center;padding:60px 0;">
    <div style="font-size:3rem;margin-bottom:16px;">🛢️</div>
    <div style="color:{COLORS['accent']};font-size:1.4rem;font-weight:600;letter-spacing:3px;">WTI CRUDE OIL</div>
    <div style="color:{COLORS['text_primary']};font-size:1.1rem;margin-top:8px;">Price Forecast & Risk Analytics Dashboard</div>
    <div style="color:{COLORS['text_secondary']};font-size:0.8rem;margin-top:24px;max-width:600px;margin-left:auto;margin-right:auto;">Multi-model ensemble forecasting with GARCH volatility modeling, Monte Carlo risk simulation, and stress testing.</div>
    <div style="color:{COLORS['text_muted']};font-size:0.7rem;margin-top:32px;">Select a page from the sidebar to explore →</div>
</div>
""",
    unsafe_allow_html=True,
)