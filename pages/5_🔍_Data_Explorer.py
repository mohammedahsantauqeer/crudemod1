from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.charts import create_correlation_heatmap
from utils.data_loader import load_actual_prices_from_db, load_features_dataset, load_predictions_from_db
from utils.style import inject_custom_css, render_page_title, render_section_title


inject_custom_css()
render_page_title("DATA EXPLORER")

features_df = load_features_dataset()
prices_df = load_actual_prices_from_db()
preds_df = load_predictions_from_db()

render_section_title("FEATURE TIME SERIES")
if not features_df.empty:
    numeric_cols = [c for c in features_df.columns if c != "date" and str(features_df[c].dtype).startswith(("float", "int"))]
    selected = st.multiselect("Select numeric features", numeric_cols[:20], default=numeric_cols[:3] if len(numeric_cols) >= 3 else numeric_cols)
    if selected:
        plot_df = features_df.copy()
        if "date" in plot_df.columns:
            plot_df["date"] = pd.to_datetime(plot_df["date"]) if plot_df["date"].dtype == object else plot_df["date"]
            st.line_chart(plot_df.set_index("date")[selected].tail(500))
        else:
            st.line_chart(plot_df[selected].tail(500))
else:
    st.info("Feature dataset artifact not available.")

render_section_title("CORRELATION HEATMAP")
if not features_df.empty:
    st.plotly_chart(create_correlation_heatmap(features_df.drop(columns=[c for c in ["date"] if c in features_df.columns])), use_container_width=True)

tab1, tab2, tab3 = st.tabs(["Features", "Daily Prices", "Predictions"])
with tab1:
    st.dataframe(features_df.tail(200), use_container_width=True)
with tab2:
    st.dataframe(prices_df.tail(200), use_container_width=True)
with tab3:
    st.dataframe(preds_df.tail(200), use_container_width=True)