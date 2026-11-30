"""Stage 04: Interactive Plotly visualizations driven strictly by derived EDA outputs.

Purpose: Build publication-grade Plotly charts for correlations, univariate
    distributions, IQR outlier boxplots, OLS scatter trendlines, and category shares.
Inputs: Cleaned DataFrame, Pearson correlation matrix, and column lists.
Outputs: Dictionary of Plotly Figure objects and HTML export file paths.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    HISTOGRAM_BINS,
    MAX_CATEGORIES,
    MIN_SAMPLE_FOR_CORR,
    OUTPUTS_DIR,
    ROUND_DECIMALS,
    TOP_NUMERIC_PLOTS,
    TRENDLINE_POINTS,
)


def generate_visualizations(
    df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> dict[str, go.Figure]:
    """Generate interactive Plotly charts from cleaned data and derived correlations.

    Purpose: Create correlation heatmap, IQR boxplots, distribution histograms,
        OLS scatter trendline, and categorical bar chart.
    Inputs:
        df: Cleaned pandas DataFrame.
        corr_matrix: Pearson correlation matrix from Stage 03.
        num_cols: List of numerical column names.
        cat_cols: List of categorical column names.
    Outputs:
        Dictionary mapping chart keys to interactive plotly.graph_objects.Figure objects.
    """
    figures: dict[str, go.Figure] = {}

    # 1. Annotated Pearson correlation heatmap
    if not corr_matrix.empty and corr_matrix.shape[0] >= MIN_SAMPLE_FOR_CORR:
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns.tolist(),
                y=corr_matrix.index.tolist(),
                colorscale="RdBu_r",
                zmin=-1.0,
                zmax=1.0,
                text=np.round(corr_matrix.values, ROUND_DECIMALS),
                texttemplate="%{text:.2f}",
                hovertemplate="%{y} vs %{x}: r = %{z:.3f}<extra></extra>",
            )
        )
        fig_hm.update_layout(title="Pearson Correlation Heatmap", height=460)
        figures["correlation_heatmap"] = fig_hm

    # 2. Independent-scale boxplots exposing IQR fences and outliers
    active_num = [c for c in num_cols if df[c].dropna().shape[0] > 0][:TOP_NUMERIC_PLOTS]
    if active_num:
        fig_box = make_subplots(rows=1, cols=len(active_num), subplot_titles=active_num)
        for idx, col in enumerate(active_num, start=1):
            fig_box.add_trace(
                go.Box(y=df[col].dropna(), name=col, boxpoints="outliers", marker_color="#4C78A8"),
                row=1,
                col=idx,
            )
        fig_box.update_layout(
            title="Numerical Feature Boxplots (Tukey IQR Outliers)",
            showlegend=False,
            height=420,
        )
        figures["boxplots"] = fig_box

        # 3. Univariate distribution histograms
        fig_hist = make_subplots(rows=1, cols=len(active_num), subplot_titles=active_num)
        for idx, col in enumerate(active_num, start=1):
            fig_hist.add_trace(
                go.Histogram(x=df[col].dropna(), nbinsx=HISTOGRAM_BINS, name=col, marker_color="#72B7B2"),
                row=1,
                col=idx,
            )
        fig_hist.update_layout(
            title="Univariate Numerical Distributions",
            showlegend=False,
            height=400,
        )
        figures["histograms"] = fig_hist

    # 4. Scatter plot with OLS trendline (y = a + bx) for strongest correlated pair
    if not corr_matrix.empty and corr_matrix.shape[0] >= MIN_SAMPLE_FOR_CORR:
        abs_vals = np.abs(corr_matrix.to_numpy(copy=True))
        np.fill_diagonal(abs_vals, np.nan)
        if not np.all(np.isnan(abs_vals)):
            r_idx, c_idx = np.unravel_index(np.nanargmax(abs_vals), abs_vals.shape)
            col_x, col_y = str(corr_matrix.columns[r_idx]), str(corr_matrix.columns[c_idx])
            r_best = float(corr_matrix.iloc[r_idx, c_idx])
            pair_df = df[[col_x, col_y]].dropna()
            if len(pair_df) >= MIN_SAMPLE_FOR_CORR and np.isfinite(r_best):
                fig_sc = go.Figure()
                fig_sc.add_trace(
                    go.Scatter(
                        x=pair_df[col_x],
                        y=pair_df[col_y],
                        mode="markers",
                        name="Observations",
                        marker={"color": "#4C78A8", "size": 8, "opacity": 0.75},
                    )
                )
                if pair_df[col_x].nunique() > 1:
                    slope, intercept = np.polyfit(pair_df[col_x], pair_df[col_y], 1)
                    x_grid = np.linspace(float(pair_df[col_x].min()), float(pair_df[col_x].max()), TRENDLINE_POINTS)
                    y_hat = intercept + slope * x_grid
                    fig_sc.add_trace(
                        go.Scatter(
                            x=x_grid,
                            y=y_hat,
                            mode="lines",
                            name=f"OLS: y = {intercept:.2f} + {slope:.2f}x",
                            line={"color": "#E45756", "width": 2},
                        )
                    )
                fig_sc.update_layout(
                    title=f"Strongest Linear Pair: {col_x} vs {col_y} (r = {r_best:.2f})",
                    xaxis_title=col_x,
                    yaxis_title=col_y,
                    height=440,
                )
                figures["scatter_ols"] = fig_sc

    # 5. Bar chart of top categorical proportions
    if cat_cols:
        primary_cat = cat_cols[0]
        vc = df[primary_cat].dropna().astype(str).value_counts().head(MAX_CATEGORIES)
        total_rows = len(df)
        if not vc.empty and total_rows > 0:
            proportions = (vc.values / total_rows).round(ROUND_DECIMALS)
            fig_bar = go.Figure(
                data=go.Bar(
                    x=vc.index.tolist(),
                    y=proportions,
                    text=[f"{p:.1%}" for p in proportions],
                    textposition="auto",
                    marker_color="#54A24B",
                )
            )
            fig_bar.update_layout(
                title=f"Top Categorical Proportions: {primary_cat} (Max {MAX_CATEGORIES})",
                xaxis_title=primary_cat,
                yaxis_title="Proportion (count / n)",
                height=420,
            )
            figures["categorical_bar"] = fig_bar

    return figures


def save_figures(figures: dict[str, go.Figure], output_dir: str | Path = OUTPUTS_DIR) -> list[Path]:
    """Persist interactive Plotly charts as standalone HTML files in outputs/.

    Purpose: Archive visual artifacts alongside JSON_EDA and executive reports.
    Inputs:
        figures: Dictionary of chart name -> Plotly Figure.
        output_dir: Destination directory path (defaults to OUTPUTS_DIR).
    Outputs:
        List of saved file Path objects.
    """
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for name, fig in figures.items():
        file_path = target_dir / f"{name}.html"
        fig.write_html(str(file_path), include_plotlyjs="cdn")
        saved_paths.append(file_path)
    return saved_paths
