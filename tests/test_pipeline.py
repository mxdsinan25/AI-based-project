"""Pytest suite verifying Stages 01–06 of the PS4 Data Insights Assistant."""

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.config import CORR_THRESHOLD, IQR_MULTIPLIER, LLM_FALLBACK_MODELS, LLM_MAX_RETRIES, LLM_RETRY_DELAY
from src.llm_insights import generate_ai_insights, generate_structured_insights
from src.loader import clean_and_split, load_and_clean, load_csv
from src.stats_engine import (
    build_json_eda,
    compute_correlations,
    compute_univariate_stats,
    detect_dual_outliers,
)
from src.visualizer import generate_visualizations


def test_loader_handles_duplicates_coercion_and_missing_values() -> None:
    """Verify Stage 01 & 02 remove exact duplicates, coerce numeric strings, and flag nulls."""
    csv_data = (
        "id,age,dept\n"
        "1, 25 ,Eng\n"
        "1, 25 ,Eng\n"
        "2,30,Sales\n"
        "3,,Eng\n"
    )
    df, audit = load_and_clean(io.StringIO(csv_data))

    assert audit["initial_shape"] == {"n_raw": 4, "k_raw": 3}
    assert audit["duplicates_removed"] == 1
    assert audit["structural"] == {"n": 3, "k": 3, "k_num": 2, "k_cat": 1}
    assert audit["rows_with_missing"] == 1
    assert audit["missing_summary"]["age"]["has_missing"] is True
    assert audit["missing_summary"]["age"]["missing_count"] == 1
    assert df.shape == (3, 3)

    # Explicitly test Stage 02 string-to-numeric coercion when CSV arrives as strings
    str_df = pd.DataFrame({"age": [" 25 ", "30", ""], "dept": ["Eng", "Sales", "Eng"]})
    coerced_df, coerced_audit = clean_and_split(str_df)
    assert "age" in coerced_audit["coerced_numeric_columns"]
    assert pd.api.types.is_numeric_dtype(coerced_df["age"])
    assert coerced_audit["missing_summary"]["age"]["missing_count"] == 1


def test_loader_rejects_empty_csv() -> None:
    """Verify Stage 01 raises ValueError on empty CSV input."""
    with pytest.raises(ValueError):
        load_csv(io.StringIO("a,b\n"))

    raw_df = pd.DataFrame({"x": [1, 1], "y": ["a", "a"]})
    cleaned, audit = clean_and_split(raw_df)
    assert len(cleaned) == 1
    assert audit["duplicates_removed"] == 1


def test_stats_engine_exact_math_and_dual_outliers() -> None:
    """Verify Stage 03 computes exact mu, sigma, IQR, Pearson r, and IQR/Z-score outliers."""
    # Construct synthetic array with one extreme outlier (1000) to trigger both IQR and |Z| > 3
    x_vals = np.array([10.0, 11.0, 12.0, 10.5, 11.5, 10.2, 10.8, 11.2, 10.9, 11.1, 10.7, 1000.0])
    y_vals = 2.0 * x_vals + 5.0
    df = pd.DataFrame({"x": x_vals, "y": y_vals, "grp": ["A"] * 8 + ["B"] * 4})

    uni = compute_univariate_stats(df, ["x", "y"], ["grp"])
    x_stats = uni["numerical"]["x"]
    q1, q3 = np.percentile(x_vals, [25.0, 75.0])
    expected_iqr = q3 - q1

    assert x_stats["mean"] == pytest.approx(float(np.mean(x_vals)), abs=1e-4)
    assert x_stats["std"] == pytest.approx(float(np.std(x_vals, ddof=1)), abs=1e-4)
    assert x_stats["iqr"] == pytest.approx(float(expected_iqr), abs=1e-4)
    assert uni["categorical"]["grp"][0]["proportion"] == pytest.approx(8 / 12, abs=1e-4)

    corr_matrix, strong_pairs = compute_correlations(df, ["x", "y"], threshold=CORR_THRESHOLD)
    assert corr_matrix.loc["x", "y"] == pytest.approx(1.0, abs=1e-6)
    assert len(strong_pairs) == 1
    assert strong_pairs[0]["r"] == pytest.approx(1.0, abs=1e-4)

    outliers = detect_dual_outliers(df, ["x", "y"])
    assert outliers["x"]["iqr_outlier_count"] == 1
    assert outliers["x"]["z_outlier_count"] == 1
    assert outliers["x"]["combined_outlier_count"] == 1
    assert outliers["x"]["upper_bound"] == pytest.approx(float(q3 + IQR_MULTIPLIER * expected_iqr), abs=1e-4)


def test_visualizer_builds_expected_plotly_figures() -> None:
    """Verify Stage 04 creates correlation heatmap, boxplots, histograms, scatter OLS, and bar chart."""
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],
            "cat": ["North", "South", "North", "East", "North"],
        }
    )
    corr_matrix, _ = compute_correlations(df, ["a", "b"])
    figs = generate_visualizations(df, corr_matrix, ["a", "b"], ["cat"])

    assert set(figs.keys()) == {
        "correlation_heatmap",
        "boxplots",
        "histograms",
        "scatter_ols",
        "categorical_bar",
    }


def test_llm_insights_handles_missing_key_network_error_and_bad_json() -> None:
    """Verify Stage 06 falls back safely on missing/placeholder keys, API errors, and invalid JSON."""
    payload = build_json_eda(
        cleaning_audit={
            "structural": {"n": 25, "k": 4, "k_num": 3, "k_cat": 1},
            "duplicates_removed": 1,
            "rows_with_missing": 2,
            "missing_summary": {
                "income": {"missing_count": 2, "missing_pct": 8.0, "has_missing": True},
            },
        },
        univariate_stats={"numerical": {}, "categorical": {}},
        strong_correlations=[{"feature_x": "spend", "feature_y": "revenue", "r": 0.92}],
        outlier_flags={
            "revenue": {
                "iqr_outlier_count": 1,
                "iqr_outlier_pct": 4.0,
                "z_outlier_count": 1,
                "z_outlier_pct": 4.0,
                "combined_outlier_count": 1,
                "combined_outlier_pct": 4.0,
                "lower_bound": 100.0,
                "upper_bound": 900.0,
                "max_abs_z": 3.4,
            }
        },
    )

    missing_res = generate_structured_insights(payload, api_key="")
    assert missing_res["status"] == "fallback"
    assert "25 cleaned rows" in missing_res["executive_summary"]

    placeholder_res = generate_structured_insights(payload, api_key="your_key_here")
    assert placeholder_res["status"] == "fallback"

    bad_json_resp = MagicMock()
    bad_json_resp.text = "{not valid json"
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = bad_json_resp

    with patch("src.llm_insights.genai.Client", return_value=mock_client):
        malformed_res = generate_structured_insights(payload, api_key="valid-test-key")
    assert malformed_res["status"] == "fallback"
    assert "Malformed structured JSON" in malformed_res["error"]

    with patch("src.llm_insights.genai.Client", side_effect=RuntimeError("network down")):
        net_res = generate_structured_insights(payload, api_key="valid-test-key")
    assert net_res["status"] == "fallback"
    assert "network down" in net_res["error"]
    assert "503" not in net_res["executive_summary"]
    assert "spend vs revenue" in net_res["executive_summary"]

    valid_json_resp = MagicMock()
    valid_json_resp.text = json.dumps(
        {
            "executive_summary": "Strong linear pattern observed.",
            "key_patterns": [
                {
                    "title": "Linear Scaling",
                    "finding": "Feature x scales linearly with y.",
                    "metric_evidence": "r = 1.0",
                }
            ],
            "data_quality_and_outliers": ["No missing values."],
            "recommendations": ["Monitor upstream sensor calibration."],
        }
    )
    mock_client.models.generate_content.return_value = valid_json_resp
    with patch("src.llm_insights.genai.Client", return_value=mock_client):
        ok_res = generate_structured_insights(payload, api_key="valid-test-key")
    assert ok_res["status"] == "ok"
    assert ok_res["key_patterns"][0]["title"] == "Linear Scaling"


def test_llm_insights_retries_503_across_fallback_models_and_builds_local_report() -> None:
    """Verify Stage 06 retries 503/429 with exponential backoff and falls back cleanly."""
    payload = build_json_eda(
        cleaning_audit={
            "structural": {"n": 25, "k": 4, "k_num": 3, "k_cat": 1},
            "duplicates_removed": 0,
            "rows_with_missing": 0,
            "missing_summary": {},
        },
        univariate_stats={"numerical": {}, "categorical": {}},
        strong_correlations=[{"feature_x": "x", "feature_y": "y", "r": 0.88}],
        outlier_flags={
            "y": {
                "iqr_outlier_count": 2,
                "iqr_outlier_pct": 8.0,
                "z_outlier_count": 1,
                "z_outlier_pct": 4.0,
                "combined_outlier_count": 2,
                "combined_outlier_pct": 8.0,
                "lower_bound": 0.0,
                "upper_bound": 10.0,
                "max_abs_z": 3.2,
            }
        },
    )

    # Case 1: Transient 503 on first attempt, recovers on second attempt with exponential backoff
    ok_resp = MagicMock()
    ok_resp.text = json.dumps(
        {
            "executive_summary": "Recovered after transient spike.",
            "key_patterns": [{"title": "Pattern", "finding": "Strong r.", "metric_evidence": "r = 0.88"}],
            "data_quality_and_outliers": ["2 outliers in y."],
            "recommendations": ["Inspect y outliers."],
        }
    )
    client_recover = MagicMock()
    client_recover.models.generate_content.side_effect = [
        RuntimeError("503 UNAVAILABLE"),
        ok_resp,
    ]
    with (
        patch("src.llm_insights.genai.Client", return_value=client_recover),
        patch("src.llm_insights.time.sleep") as mock_sleep,
    ):
        recovered = generate_ai_insights(payload, api_key="valid-test-key", model="gemini-2.5-flash")
    assert recovered["status"] == "ok"
    mock_sleep.assert_called_once_with(LLM_RETRY_DELAY * (2**0))

    # Case 2: All fallback models exhaust retries on 503/429 -> deterministic local summary
    client_overload = MagicMock()
    client_overload.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
    with (
        patch.dict("os.environ", {"GEMINI_MODEL": ""}),
        patch("src.llm_insights.genai.Client", return_value=client_overload),
        patch("src.llm_insights.time.sleep") as mock_sleep_all,
    ):
        fallback_res = generate_ai_insights(payload, api_key="valid-test-key", model="gemini-2.5-flash")

    assert fallback_res["status"] == "fallback"
    assert client_overload.models.generate_content.call_count == len(LLM_FALLBACK_MODELS) * LLM_MAX_RETRIES
    assert mock_sleep_all.call_count == len(LLM_FALLBACK_MODELS) * LLM_MAX_RETRIES - 1
    assert "429" not in fallback_res["executive_summary"]
    assert "25 cleaned rows" in fallback_res["executive_summary"]
    assert "x vs y" in fallback_res["executive_summary"]
    assert "8.0%" in fallback_res["executive_summary"]


def test_sample_dataset_loads_end_to_end() -> None:
    """Verify the intentional data/sample_data.csv fixture loads cleanly."""
    sample_path = Path("data/sample_data.csv")
    df, audit = load_and_clean(sample_path)
    assert not df.empty
    assert audit["structural"]["n"] == 25
    assert audit["structural"]["k"] == 8
