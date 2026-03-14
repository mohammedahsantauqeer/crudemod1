from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.charts import create_return_distribution, create_stress_test_chart, create_var_horizon_chart
from utils.data_loader import load_cvar_table, load_event_probabilities, load_risk_report_summary, load_simulation_summary, load_stress_test_results, load_var_table
from utils.style import inject_custom_css, render_page_title, render_risk_table_html, render_section_title


inject_custom_css()
render_page_title("RISK ANALYTICS")

var_df = load_var_table()
cvar_df = load_cvar_table()
stress_df = load_stress_test_results()
events_df = load_event_probabilities()
summary_text = load_risk_report_summary()
simulation_summary = load_simulation_summary()

left, right = st.columns([1.1, 1])
with left:
    render_section_title("VAR TERM STRUCTURE")
    if not var_df.empty:
        st.plotly_chart(create_var_horizon_chart(var_df), use_container_width=True)
    else:
        st.info("VaR table not available.")
with right:
    render_section_title("STRESS TESTS")
    if not stress_df.empty:
        st.plotly_chart(create_stress_test_chart(stress_df), use_container_width=True)
    else:
        st.info("Stress test results not available.")

tab1, tab2, tab3 = st.tabs(["VaR / CVaR", "Event Probabilities", "Narrative Summary"])
with tab1:
    cols = st.columns(2)
    with cols[0]:
        if not var_df.empty:
            rows = [[str(int(r.horizon)), f"{float(r.confidence):.0%}", f"{float(r.var_pct):.2f}%", f"${float(r.var_dollar):.2f}"] for r in var_df.itertuples(index=False)]
            render_risk_table_html(["Horizon", "Conf.", "VaR %", "VaR $"] , rows)
    with cols[1]:
        if not cvar_df.empty:
            rows = [[str(int(r.horizon)), f"{float(r.confidence):.0%}", f"{float(r.cvar_pct):.2f}%", f"${float(r.cvar_dollar):.2f}"] for r in cvar_df.itertuples(index=False)]
            render_risk_table_html(["Horizon", "Conf.", "CVaR %", "CVaR $"] , rows)
with tab2:
    if not events_df.empty:
        st.dataframe(events_df, use_container_width=True)
    else:
        st.info("Event probabilities not available.")
with tab3:
    st.code(summary_text or "Risk summary text not found.")

render_section_title("RETURN DISTRIBUTION")
var_95 = float(var_df[(var_df["horizon"] == 1) & (var_df["confidence"] == 0.95)]["var_pct"].iloc[0]) if not var_df.empty else None
var_99 = float(var_df[(var_df["horizon"] == 1) & (var_df["confidence"] == 0.99)]["var_pct"].iloc[0]) if not var_df.empty else None
st.plotly_chart(create_return_distribution(simulation_summary, var_95, var_99), use_container_width=True)