"""Stage 07: Executive Streamlit dashboard and full report persistence for PS4.

Purpose: Orchestrate Stages 01–06 in a clean executive UI with zero raw JSON dumps,
    zero raw code blocks, and zero frontend API key inputs, plus export to outputs/.
Inputs: Uploaded CSV or local CSV path via Streamlit sidebar controls.
Outputs: Interactive dashboard rendering and saved artifacts in outputs/.
"""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure repository root is importable when launched via `streamlit run src/main.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CORR_THRESHOLD, OUTPUTS_DIR, PREVIEW_ROWS  # noqa: E402
from src.loader import load_and_clean  # noqa: E402
from src.llm_insights import generate_structured_insights, get_api_key_status  # noqa: E402
from src.stats_engine import (  # noqa: E402
    build_json_eda,
    compute_correlations,
    compute_univariate_stats,
    detect_dual_outliers,
)
from src.visualizer import generate_visualizations, save_figures  # noqa: E402


def format_markdown_report(json_eda: dict[str, Any], json_report: dict[str, Any]) -> str:
    """Format JSON_EDA and JSON_REPORT into a clean executive Markdown document.

    Purpose: Produce a human-readable downloadable report for Stage 07 persistence.
    Inputs:
        json_eda: Aggregate EDA payload from Stage 03.
        json_report: Structured insight report from Stage 06.
    Outputs:
        Formatted Markdown string ready for file export and UI download.
    """
    struct = json_eda["structural"]
    lines = [
        "# PS4: AI-Based Data Insights Report",
        "",
        "## Dataset Structural Summary",
        f"- **Rows ($n$):** {struct['n']}",
        f"- **Columns ($k$):** {struct['k']} ({struct['k_num']} numerical, {struct['k_cat']} categorical)",
        f"- **Duplicates Removed:** {json_eda['cleaning_audit']['duplicates_removed']}",
        f"- **Rows with Missing Values:** {json_eda['cleaning_audit']['rows_with_missing']}",
        "",
        "## Executive Summary",
        json_report.get("executive_summary", ""),
        "",
        "## Key Patterns",
    ]
    for pattern in json_report.get("key_patterns", []):
        lines.append(
            f"- **{pattern.get('title', 'Pattern')}**: {pattern.get('finding', '')} "
            f"*(Evidence: {pattern.get('metric_evidence', '')})*"
        )
    lines.extend(["", "## Data Quality & Outliers"])
    for item in json_report.get("data_quality_and_outliers", []):
        lines.append(f"- {item}")
    lines.extend(["", "## Actionable Recommendations"])
    for rec in json_report.get("recommendations", []):
        lines.append(f"- {rec}")
    return "\n".join(lines) + "\n"


def save_full_report(
    figures: dict[str, Any],
    json_eda: dict[str, Any],
    json_report: dict[str, Any],
    output_dir: str | Path = OUTPUTS_DIR,
) -> tuple[Path, str]:
    """Save Plotly charts, JSON_EDA, JSON_REPORT, and Markdown report to outputs/.

    Purpose: Persist all Stage 04 and Stage 06 artifacts for reproducible delivery.
    Inputs:
        figures: Plotly Figure dictionary from Stage 04.
        json_eda: Aggregate EDA dictionary from Stage 03.
        json_report: Structured insight dictionary from Stage 06.
        output_dir: Target output directory (defaults to OUTPUTS_DIR).
    Outputs:
        Tuple of (markdown_report_path, markdown_text).
    """
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    save_figures(figures, target_dir)

    (target_dir / "json_eda.json").write_text(json.dumps(json_eda, indent=2), encoding="utf-8")
    (target_dir / "json_report.json").write_text(json.dumps(json_report, indent=2), encoding="utf-8")

    md_text = format_markdown_report(json_eda, json_report)
    md_path = target_dir / "executive_report.md"
    md_path.write_text(md_text, encoding="utf-8")
    return md_path, md_text


def _render_insight_cards(json_report: dict[str, Any]) -> None:
    """Render structured JSON_REPORT fields as executive Streamlit UI cards.

    Purpose: Present plain-English findings without exposing raw JSON blocks.
    Inputs:
        json_report: Validated report dictionary from generate_structured_insights.
    Outputs: None (writes formatted Streamlit components).
    """
    if json_report.get("status") == "fallback":
        st.warning("Gemini API unavailable or unconfigured — displaying deterministic local statistical summary.")

    st.markdown("#### Executive Summary")
    st.info(json_report.get("executive_summary", "No summary available."))

    st.markdown("#### Key Patterns")
    patterns = json_report.get("key_patterns", [])
    if patterns:
        cols = st.columns(min(len(patterns), 2))
        for idx, pattern in enumerate(patterns):
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"**{pattern.get('title', 'Pattern')}**")
                    st.write(pattern.get("finding", ""))
                    st.caption(f"Evidence: {pattern.get('metric_evidence', 'N/A')}")

    col_dq, col_rec = st.columns(2)
    with col_dq:
        st.markdown("#### Data Quality & Outliers")
        for item in json_report.get("data_quality_and_outliers", []):
            st.markdown(f"- {item}")
    with col_rec:
        st.markdown("#### Actionable Recommendations")
        for rec in json_report.get("recommendations", []):
            st.markdown(f"- {rec}")


def main() -> None:
    """Execute the Stage 07 executive Streamlit Data Insights Assistant dashboard.

    Purpose: Coordinate file upload, 7-stage EDA execution, interactive Plotly
        rendering, Gemini structured synthesis, and full report export.
    Inputs: None (interactive Streamlit widgets and .env configuration).
    Outputs: None (renders dashboard and saves artifacts to outputs/).
    """
    st.set_page_config(page_title="PS4: AI Data Insights Assistant", layout="wide")
    st.title("PS4: AI-Based Data Insights Assistant")
    st.caption("Automated tabular EDA, NumPy/SciPy anomaly detection, Plotly visuals, and structured AI synthesis.")

    key_ok, key_msg = get_api_key_status()
    if key_ok:
        st.sidebar.success(key_msg)
    else:
        st.sidebar.error(key_msg)

    with st.sidebar:
        st.header("Dataset & Parameters")
        uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
        csv_path = st.text_input("Or local CSV path", placeholder="data/sample_data.csv")
        corr_threshold = st.slider(
            "Strong correlation cutoff |r|",
            min_value=0.1,
            max_value=0.95,
            value=CORR_THRESHOLD,
            step=0.05,
        )

    source: Any = uploaded_file if uploaded_file is not None else (csv_path.strip() or None)
    if source is None:
        st.info("Upload a CSV file or enter a local CSV path in the sidebar to run the pipeline.")
        return

    try:
        clean_df, audit = load_and_clean(source)
    except Exception as exc:
        st.error(f"Could not load CSV: {exc}")
        return

    num_cols = audit["numerical_columns"]
    cat_cols = audit["categorical_columns"]
    struct = audit["structural"]

    univariate = compute_univariate_stats(clean_df, num_cols, cat_cols)
    corr_matrix, strong_pairs = compute_correlations(clean_df, num_cols, threshold=corr_threshold)
    outlier_flags = detect_dual_outliers(clean_df, num_cols)
    json_eda = build_json_eda(audit, univariate, strong_pairs, outlier_flags)
    figures = generate_visualizations(clean_df, corr_matrix, num_cols, cat_cols)

    # Executive KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Rows (n)", struct["n"])
    k2.metric("Columns (k)", struct["k"])
    k3.metric("Numerical", struct["k_num"])
    k4.metric("Categorical", struct["k_cat"])
    k5.metric("Duplicates Removed", audit["duplicates_removed"])

    # Clean analytical tables (explicit if/else blocks inside tabs, zero raw JSON dumps)
    st.subheader("Statistical Profile & Data Quality")
    tab_prev, tab_num, tab_cat, tab_corr, tab_out = st.tabs(
        ["Preview & Missingness", "Univariate Stats", "Categorical Shares", "Correlations", "Dual Outliers"]
    )
    with tab_prev:
        st.dataframe(clean_df.head(PREVIEW_ROWS), width="stretch")
        missing_df = pd.DataFrame(audit["missing_summary"]).T
        st.dataframe(missing_df, width="stretch")
    with tab_num:
        if univariate["numerical"]:
            st.dataframe(pd.DataFrame(univariate["numerical"]).T, width="stretch")
        else:
            st.info("No numerical columns detected.")
    with tab_cat:
        cat_rows = [
            {"column": col, **entry}
            for col, entries in univariate["categorical"].items()
            for entry in entries
        ]
        if cat_rows:
            st.dataframe(pd.DataFrame(cat_rows), width="stretch")
        else:
            st.info("No categorical columns detected.")
    with tab_corr:
        if strong_pairs:
            st.dataframe(pd.DataFrame(strong_pairs), width="stretch")
        else:
            st.info(f"No feature pairs met |r| >= {corr_threshold:.2f}.")
    with tab_out:
        if outlier_flags:
            st.dataframe(pd.DataFrame(outlier_flags).T, width="stretch")
        else:
            st.info("No numerical columns available for outlier detection.")

    # Interactive Plotly charts
    st.subheader("Interactive Visualizations")
    chart_items = list(figures.values())
    for idx in range(0, len(chart_items), 2):
        row_cols = st.columns(2)
        for col_slot, fig in zip(row_cols, chart_items[idx : idx + 2]):
            with col_slot:
                st.plotly_chart(fig, width="stretch")

    # Stage 06 synthesis & Stage 07 full report export
    st.subheader("Executive AI Insights")
    if "json_report" not in st.session_state:
        st.session_state["json_report"] = None

    if st.button("Generate Executive Insights", type="primary"):
        with st.spinner("Synthesizing structured insights..."):
            st.session_state["json_report"] = generate_structured_insights(json_eda)

    current_report = st.session_state.get("json_report")
    if current_report is not None:
        _render_insight_cards(current_report)
        md_path, md_text = save_full_report(figures, json_eda, current_report)
        st.download_button(
            label="Download Full Report",
            data=md_text,
            file_name="executive_report.md",
            mime="text/markdown",
            help=f"Also saved charts and reports to {md_path.parent}/",
        )
        st.caption(f"Saved interactive charts, JSON_EDA, JSON_REPORT, and Markdown report to `{md_path.parent}/`.")


if __name__ == "__main__":
    main()
