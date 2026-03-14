from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.charts import create_fan_chart
from utils.data_loader import get_latest_prediction, get_latest_price, load_confidence_intervals, load_event_probabilities, load_fan_chart_data, load_var_table
from utils.style import inject_custom_css, render_metric_card, render_page_title, render_risk_table_html, render_section_title


inject_custom_css()
render_page_title("EXECUTIVE SUMMARY")

current_price, price_date = get_latest_price()
latest_pred = get_latest_prediction("ensemble")
var_df = load_var_table()
fan_df = load_fan_chart_data()
ci_df = load_confidence_intervals()
events_df = load_event_probabilities()

pred_price = float(latest_pred["predicted_price"]) if latest_pred is not None and "predicted_price" in latest_pred.index else None
pred_direction = latest_pred["predicted_direction"] if latest_pred is not None and "predicted_direction" in latest_pred.index else None
var_1d_95 = None
if not var_df.empty:
    row = var_df[(var_df["horizon"] == 1) & (var_df["confidence"] == 0.95)]
    if not row.empty:
        var_1d_95 = float(row["var_pct"].iloc[0])

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    render_metric_card("CURRENT PRICE", f"${current_price:.2f}" if current_price is not None else "N/A")
with col2:
    render_metric_card("FORECAST", f"${pred_price:.2f}" if pred_price is not None else "N/A")
with col3:
    render_metric_card("SIGNAL", str(pred_direction).upper() if pred_direction is not None else "N/A")
with col4:
    render_metric_card("1D VAR 95%", f"{var_1d_95:.2f}%" if var_1d_95 is not None else "N/A")
with col5:
    render_metric_card("PRICE DATE", price_date.strftime("%Y-%m-%d") if price_date is not None else "N/A")

render_section_title("MONTE CARLO FAN CHART")
if not fan_df.empty and current_price is not None:
    st.plotly_chart(create_fan_chart(fan_df, current_price), use_container_width=True)
else:
    st.info("Fan chart data not available yet.")

left, right = st.columns([1.3, 1])
with left:
    render_section_title("CONFIDENCE INTERVALS")
    if not ci_df.empty:
        rows = [[str(int(r.horizon)), f"{float(r.ci_level):.0%}", f"${float(r.lower_price):.2f}", f"${float(r.median_price):.2f}", f"${float(r.upper_price):.2f}"] for r in ci_df.itertuples(index=False)]
        render_risk_table_html(["Horizon", "CI", "Lower", "Median", "Upper"], rows)
    else:
        st.info("Confidence interval artifacts not found.")
with right:
    render_section_title("EVENT PROBABILITIES")
    if not events_df.empty:
        subset = events_df[events_df["horizon"] == 5]
        rows = [[str(r.event), f"{float(r.probability_pct):.2f}%"] for r in subset.itertuples(index=False)]
        render_risk_table_html(["5-Day Event", "Probability"], rows)
    else:
        st.info("Event probability artifacts not found.")