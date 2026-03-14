from __future__ import annotations

import streamlit as st


COLORS = {
    "bg_primary": "#0a0a0a",
    "bg_card": "#111111",
    "bg_card_border": "#1e1e1e",
    "bg_hover": "#1a1a1a",
    "bg_input": "#0f0f0f",
    "accent": "#00d4aa",
    "accent_dim": "rgba(0,212,170,0.15)",
    "positive": "#00c853",
    "negative": "#ff1744",
    "warning": "#ffd740",
    "neutral": "#888888",
    "text_primary": "#e0e0e0",
    "text_secondary": "#888888",
    "text_muted": "#555555",
    "grid": "#1a1a1a",
    "zeroline": "#333333",
    "fan_99": "rgba(0, 212, 170, 0.06)",
    "fan_95": "rgba(0, 212, 170, 0.12)",
    "fan_90": "rgba(0, 212, 170, 0.20)",
    "fan_50": "rgba(0, 212, 170, 0.35)",
    "fan_median": "#00d4aa",
    "model_garch": "#ff6b6b",
    "model_xgboost": "#4ecdc4",
    "model_lstm": "#45b7d1",
    "model_ensemble": "#00d4aa",
    "model_rf": "#96ceb4",
    "model_elastic": "#ffeaa7",
    "actual": "#ffffff",
}

FONTS = {
    "numbers": "JetBrains Mono, Consolas, Monaco, monospace",
    "body": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
    "heading": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
}


def inject_custom_css() -> None:
    st.markdown(
        """
    <style>
    .stApp { background-color: #0a0a0a; }
    [data-testid="stSidebar"] { background-color: #0f0f0f; border-right: 1px solid #1e1e1e; }
    [data-testid="stSidebar"] .stMarkdown h1 { color: #00d4aa; font-size: 1.1rem; letter-spacing: 2px; text-transform: uppercase; }
    [data-testid="stMetric"] { background-color: #111111; border: 1px solid #1e1e1e; border-radius: 8px; padding: 16px; }
    [data-testid="stMetricLabel"] { color: #888888 !important; font-size: 0.75rem !important; text-transform: uppercase !important; letter-spacing: 1.5px !important; }
    [data-testid="stMetricValue"] { color: #e0e0e0 !important; font-family: 'JetBrains Mono', 'Consolas', monospace !important; font-size: 1.8rem !important; }
    [data-testid="stMetricDelta"] > div { font-family: 'JetBrains Mono', 'Consolas', monospace !important; }
    .stDataFrame { background-color: #111111; border: 1px solid #1e1e1e; border-radius: 8px; }
    hr { border-color: #1e1e1e; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background-color: #111111; border: 1px solid #1e1e1e; border-radius: 6px; color: #888888; }
    .stTabs [aria-selected="true"] { background-color: #1a1a1a; border-color: #00d4aa; color: #00d4aa; }
    .metric-card { background-color: #111111; border: 1px solid #1e1e1e; border-radius: 8px; padding: 20px; margin-bottom: 12px; }
    .metric-card .label { color: #888888; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 4px; }
    .metric-card .value { color: #e0e0e0; font-family: 'JetBrains Mono', monospace; font-size: 1.8rem; font-weight: 600; }
    .metric-card .delta-positive { color: #00c853; font-family: 'JetBrains Mono', monospace; font-size: 0.9rem; }
    .metric-card .delta-negative { color: #ff1744; font-family: 'JetBrains Mono', monospace; font-size: 0.9rem; }
    .page-title { color: #e0e0e0; font-size: 1.4rem; font-weight: 600; letter-spacing: 1px; border-bottom: 2px solid #00d4aa; padding-bottom: 8px; margin-bottom: 24px; }
    .section-title { color: #00d4aa; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 2px; margin-top: 32px; margin-bottom: 16px; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    .status-label { color: #888888; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; }
    </style>
    """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, delta: str | None = None, delta_color: str | None = None) -> None:
    delta_html = ""
    if delta:
        _ = delta_color
        delta_class = "delta-positive" if not delta.startswith("-") else "delta-negative"
        arrow = "▲" if not delta.startswith("-") else "▼"
        delta_html = f'<div class="{delta_class}">{arrow} {delta}</div>'
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        {delta_html}
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def render_page_title(text: str) -> None:
    st.markdown(f'<div class="page-title">{text}</div>', unsafe_allow_html=True)


def render_risk_table_html(headers: list[str], rows: list[list[str]]) -> None:
    header_html = "".join(
        f'<th style="color:{COLORS["accent"]};font-size:0.75rem;text-transform:uppercase;letter-spacing:1.5px;padding:8px 12px;text-align:right;border-bottom:1px solid {COLORS["bg_card_border"]};">{h}</th>'
        for h in headers
    )
    rows_html = ""
    for row in rows:
        cells = ""
        for i, cell in enumerate(row):
            style = f'color:{COLORS["text_primary"]};font-family:JetBrains Mono,monospace;font-size:0.85rem;padding:6px 12px;text-align:right;border-bottom:1px solid {COLORS["bg_primary"]};'
            if i == 0:
                style += f'text-align:left;color:{COLORS["text_secondary"]};'
            cells += f'<td style="{style}">{cell}</td>'
        rows_html += f"<tr>{cells}</tr>"
    st.markdown(
        f"""
    <div style="background-color:{COLORS['bg_card']};border:1px solid {COLORS['bg_card_border']};border-radius:8px;padding:16px;overflow-x:auto;">
        <table style="width:100%;border-collapse:collapse;">
            <thead><tr>{header_html}</tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_status_indicator(label: str, online: bool = True) -> None:
    color = COLORS["positive"] if online else COLORS["negative"]
    st.markdown(
        f"""
    <div style="margin:4px 0;">
        <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background-color:{color};margin-right:6px;"></span>
        <span class="status-label">{label}</span>
    </div>
    """,
        unsafe_allow_html=True,
    )