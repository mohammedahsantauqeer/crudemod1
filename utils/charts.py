from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.style import COLORS


def get_base_layout(**overrides):
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=COLORS["bg_primary"],
        font=dict(family="JetBrains Mono, Consolas, Monaco, monospace", color=COLORS["text_primary"], size=12),
        xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["zeroline"], showgrid=True, gridwidth=1),
        yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["zeroline"], showgrid=True, gridwidth=1),
        margin=dict(l=50, r=30, t=50, b=40),
        hoverlabel=dict(bgcolor=COLORS["bg_card"], font_color=COLORS["text_primary"], bordercolor=COLORS["accent"]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["text_secondary"], size=11)),
    )
    layout.update(overrides)
    return layout


def create_fan_chart(fan_data: pd.DataFrame, current_price: float) -> go.Figure:
    fig = go.Figure()
    if fan_data.empty:
        return fig
    days = fan_data["day"]
    for upper, lower, fill, name in [("p99", "p1", COLORS["fan_99"], "99% CI"), ("p95", "p5", COLORS["fan_95"], "95% CI"), ("p90", "p10", COLORS["fan_90"], "90% CI"), ("p75", "p25", COLORS["fan_50"], "50% CI")]:
        fig.add_trace(go.Scatter(x=pd.concat([days, days[::-1]]), y=pd.concat([fan_data[upper], fan_data[lower][::-1]]), fill="toself", fillcolor=fill, line=dict(color="rgba(0,0,0,0)"), name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=days, y=fan_data["p50"], mode="lines", name="Median Forecast", line=dict(color=COLORS["fan_median"], width=2.5)))
    fig.add_hline(y=current_price, line_dash="dot", line_color=COLORS["text_secondary"], annotation_text=f"Current: ${current_price:.2f}")
    fig.update_layout(**get_base_layout(title=dict(text="30-DAY MONTE CARLO PRICE FORECAST", font=dict(size=14, color=COLORS["accent"])), xaxis_title="Days Ahead", yaxis_title="WTI Price ($)", height=500, legend=dict(orientation="h", y=1.02, x=1)))
    return fig


def create_stress_test_chart(stress_data: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if stress_data.empty:
        return fig
    var_col = "var_95_5d" if "var_95_5d" in stress_data.columns else stress_data.select_dtypes(include=[np.number]).columns[0]
    stress_sorted = stress_data.sort_values(var_col, ascending=True)
    colors = [COLORS["negative"] if v > 15 else COLORS["warning"] if v > 10 else COLORS["accent"] for v in stress_sorted[var_col]]
    fig.add_trace(go.Bar(y=stress_sorted["scenario"], x=stress_sorted[var_col], orientation="h", marker=dict(color=colors), text=[f"{v:.1f}%" for v in stress_sorted[var_col]], textposition="outside"))
    fig.update_layout(**get_base_layout(title=dict(text="STRESS TEST — VaR(95%, 5-DAY)", font=dict(size=14, color=COLORS["accent"])), xaxis_title="Value at Risk (%)", height=400, showlegend=False))
    return fig


def create_feature_importance_chart(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    fig = go.Figure()
    if importance_df.empty or "feature_name" not in importance_df.columns:
        return fig
    imp_col = "importance_pct" if "importance_pct" in importance_df.columns else "importance"
    top = importance_df.nlargest(top_n, imp_col).sort_values(imp_col, ascending=True)
    fig.add_trace(go.Bar(y=top["feature_name"], x=top[imp_col], orientation="h", marker=dict(color=top[imp_col], colorscale=[[0, COLORS["bg_hover"]], [1, COLORS["accent"]]]), text=[f"{v:.2%}" if v <= 1 else f"{v:.2f}" for v in top[imp_col]], textposition="outside"))
    fig.update_layout(**get_base_layout(title=dict(text="FEATURE IMPORTANCE — TOP 15", font=dict(size=14, color=COLORS["accent"])), xaxis_title="Importance", height=500, showlegend=False))
    return fig


def create_model_comparison_chart(comparison_df: pd.DataFrame, metric: str = "rmse") -> go.Figure:
    fig = go.Figure()
    if comparison_df.empty or "model_name" not in comparison_df.columns or metric not in comparison_df.columns:
        return fig
    ascending = metric in {"rmse", "mae", "mape"}
    sorted_df = comparison_df.sort_values(metric, ascending=ascending)
    colors = [COLORS["accent"] if i == 0 else COLORS["neutral"] for i in range(len(sorted_df))]
    fig.add_trace(go.Bar(x=sorted_df["model_name"], y=sorted_df[metric], marker=dict(color=colors), text=[f"{v:.2%}" if metric == "directional_accuracy" else f"{v:.4f}" for v in sorted_df[metric]], textposition="outside"))
    fig.update_layout(**get_base_layout(title=dict(text=f"MODEL COMPARISON — {metric.upper().replace('_', ' ')}", font=dict(size=14, color=COLORS["accent"])), yaxis_title=metric.replace("_", " ").title(), height=400, showlegend=False))
    return fig


def create_actual_vs_predicted_chart(actual_df: pd.DataFrame, predictions_df: pd.DataFrame, model_name: str = "ensemble") -> go.Figure:
    fig = go.Figure()
    if not actual_df.empty and {"date", "wti_close"}.issubset(actual_df.columns):
        fig.add_trace(go.Scatter(x=actual_df["date"], y=actual_df["wti_close"], mode="lines", name="Actual", line=dict(color=COLORS["actual"], width=1.5)))
    if not predictions_df.empty:
        model_preds = predictions_df[predictions_df["model_name"].str.contains(model_name, case=False, na=False)].copy()
        if not model_preds.empty:
            xcol = "target_date" if "target_date" in model_preds.columns else "prediction_date"
            fig.add_trace(go.Scatter(x=model_preds[xcol], y=model_preds["predicted_price"], mode="lines+markers", name=f"{model_name} Prediction", line=dict(color=COLORS["accent"], width=1.5)))
            ci_data = model_preds.dropna(subset=["confidence_interval_low", "confidence_interval_high"]) if {"confidence_interval_low", "confidence_interval_high"}.issubset(model_preds.columns) else pd.DataFrame()
            if not ci_data.empty:
                fig.add_trace(go.Scatter(x=pd.concat([ci_data[xcol], ci_data[xcol][::-1]]), y=pd.concat([ci_data["confidence_interval_high"], ci_data["confidence_interval_low"][::-1]]), fill="toself", fillcolor=COLORS["fan_95"], line=dict(color="rgba(0,0,0,0)"), name="95% CI", hoverinfo="skip"))
    fig.update_layout(**get_base_layout(title=dict(text=f"ACTUAL vs PREDICTED — {model_name.upper()}", font=dict(size=14, color=COLORS["accent"])), xaxis_title="Date", yaxis_title="WTI Price ($)", height=500))
    return fig


def create_return_distribution(simulation_data: dict | None, var_95: float | None = None, var_99: float | None = None) -> go.Figure:
    fig = go.Figure()
    returns_1d = np.array([0.0])
    if simulation_data and "paths_shape" in simulation_data and "confidence_intervals" in simulation_data:
        paths = simulation_data.get("paths")
        if isinstance(paths, np.ndarray) and paths.shape[1] > 1:
            returns_1d = (paths[:, 1] - paths[:, 0]) / paths[:, 0] * 100.0
    fig.add_trace(go.Histogram(x=returns_1d, nbinsx=60, marker=dict(color=COLORS["accent"]), opacity=0.7))
    if var_95 is not None:
        fig.add_vline(x=-var_95, line_dash="dash", line_color=COLORS["warning"])
    if var_99 is not None:
        fig.add_vline(x=-var_99, line_dash="dash", line_color=COLORS["negative"])
    fig.update_layout(**get_base_layout(title=dict(text="SIMULATED 1-DAY RETURN DISTRIBUTION", font=dict(size=14, color=COLORS["accent"])), xaxis_title="Return (%)", yaxis_title="Frequency", height=400, showlegend=False))
    return fig


def create_var_horizon_chart(var_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if var_df.empty:
        return fig
    for conf, color, dash in [(0.95, COLORS["warning"], "solid"), (0.99, COLORS["negative"], "dash")]:
        subset = var_df[var_df["confidence"] == conf]
        if not subset.empty:
            fig.add_trace(go.Scatter(x=subset["horizon"], y=subset["var_pct"], mode="lines+markers", name=f"VaR {int(conf*100)}%", line=dict(color=color, width=2, dash=dash)))
    fig.update_layout(**get_base_layout(title=dict(text="VALUE AT RISK BY HORIZON", font=dict(size=14, color=COLORS["accent"])), xaxis_title="Horizon (Days)", yaxis_title="VaR (%)", height=400))
    return fig


def create_ablation_chart(ablation_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if ablation_df.empty:
        return fig
    metric_col = "directional_accuracy" if "directional_accuracy" in ablation_df.columns else "rmse"
    ascending = metric_col != "directional_accuracy"
    sorted_df = ablation_df.sort_values(metric_col, ascending=ascending)
    labels = sorted_df["model_name"].astype(str) + " / " + sorted_df["feature_subset"].astype(str)
    fig.add_trace(go.Bar(x=sorted_df[metric_col], y=labels, orientation="h", marker=dict(color=COLORS["accent"]), text=[f"{v:.2%}" if metric_col == "directional_accuracy" else f"{v:.4f}" for v in sorted_df[metric_col]], textposition="outside"))
    fig.update_layout(**get_base_layout(title=dict(text="ABLATION STUDY", font=dict(size=14, color=COLORS["accent"])), xaxis_title=metric_col.replace("_", " ").title(), height=max(400, len(sorted_df) * 35), showlegend=False))
    return fig


def create_correlation_heatmap(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return fig
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        return fig
    numeric_df = numeric_df.iloc[:, :top_n]
    corr = numeric_df.corr()
    fig.add_trace(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale=[[0, COLORS["negative"]], [0.5, COLORS["bg_primary"]], [1, COLORS["accent"]]], zmin=-1, zmax=1))
    fig.update_layout(**get_base_layout(title=dict(text="FEATURE CORRELATION MATRIX", font=dict(size=14, color=COLORS["accent"])), height=600))
    return fig