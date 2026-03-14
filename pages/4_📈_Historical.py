from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.charts import create_actual_vs_predicted_chart, create_model_comparison_chart
from utils.data_loader import load_actual_prices_from_db, load_backtest_predictions, load_model_performance_from_db, load_predictions_from_db
from utils.style import inject_custom_css, render_page_title, render_section_title


inject_custom_css()
render_page_title("HISTORICAL")

actual_df = load_actual_prices_from_db()
predictions_df = load_predictions_from_db()
perf_df = load_model_performance_from_db()
backtest_df = load_backtest_predictions()

model_name = st.selectbox("Model", sorted(predictions_df["model_name"].dropna().unique().tolist()) if not predictions_df.empty else ["ensemble"])

render_section_title("ACTUAL VS PREDICTED")
st.plotly_chart(create_actual_vs_predicted_chart(actual_df, predictions_df, model_name), use_container_width=True)

render_section_title("ROLLING PERFORMANCE")
if not perf_df.empty:
    metric = st.selectbox("Rolling metric", [c for c in ["rolling_rmse_30d", "rolling_mae_30d", "directional_accuracy_30d"] if c in perf_df.columns])
    perf_plot = perf_df[perf_df["model_name"].str.contains(model_name, case=False, na=False)] if "model_name" in perf_df.columns else perf_df
    if not perf_plot.empty:
        st.line_chart(perf_plot.set_index("evaluation_date")[[metric]])
    st.dataframe(perf_df.tail(50), use_container_width=True)
else:
    st.info("Model performance table is sparse or unavailable.")

render_section_title("BACKTEST ARTIFACT")
if not backtest_df.empty:
    st.dataframe(backtest_df, use_container_width=True)
else:
    st.info("Backtest predictions artifact is sparse or unavailable.")