from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.charts import create_ablation_chart, create_feature_importance_chart, create_model_comparison_chart
from utils.data_loader import load_ablation_results, load_feature_importance, load_model_comparison
from utils.style import inject_custom_css, render_page_title, render_section_title


inject_custom_css()
render_page_title("MODEL PERFORMANCE")

comparison_df = load_model_comparison()
importance_df = load_feature_importance()
ablation_df = load_ablation_results()

metric = st.selectbox("Comparison metric", [c for c in ["rmse", "mae", "directional_accuracy", "r_squared"] if c in comparison_df.columns] or ["rmse"])

render_section_title("MODEL COMPARISON")
if not comparison_df.empty:
    st.plotly_chart(create_model_comparison_chart(comparison_df, metric), use_container_width=True)
    st.dataframe(comparison_df, use_container_width=True)
else:
    st.info("Model comparison artifact is sparse or unavailable.")

render_section_title("FEATURE IMPORTANCE")
if not importance_df.empty:
    st.plotly_chart(create_feature_importance_chart(importance_df), use_container_width=True)
    st.dataframe(importance_df.head(20), use_container_width=True)
else:
    st.info("Feature importance artifact is not available.")

render_section_title("ABLATION STUDY")
if not ablation_df.empty:
    st.plotly_chart(create_ablation_chart(ablation_df), use_container_width=True)
    st.dataframe(ablation_df, use_container_width=True)
else:
    st.info("Ablation results artifact is sparse or unavailable.")