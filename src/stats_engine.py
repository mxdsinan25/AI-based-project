"""Stage 03: NumPy and SciPy statistical engine, correlations, and dual outlier detection.

Purpose: Compute exact univariate statistics, Pearson correlations, dual IQR and
    Z-score anomaly flags, and assemble the row-free JSON_EDA payload.
Inputs: Cleaned DataFrame and cleaning_audit from Stage 02.
Outputs: Univariate metrics, correlation matrix, strong pairs, outlier flags, and JSON_EDA.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.config import (
    CORR_THRESHOLD,
    IQR_MULTIPLIER,
    MIN_SAMPLE_FOR_CORR,
    MIN_SAMPLE_FOR_SKEW,
    MIN_STD_EPSILON,
    PCT_ROUND_DECIMALS,
    PCT_SCALE,
    PERCENTILES_QUARTILES,
    ROUND_DECIMALS,
    TOP_CATEGORIES_SUMMARY,
    Z_SCORE_THRESHOLD,
)


def compute_univariate_stats(
    df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]
) -> dict[str, dict[str, Any]]:
    """Compute univariate numerical and categorical statistics with NumPy and SciPy.

    Purpose: Derive mu, sigma^2, sigma, Q1, Q2, Q3, IQR, min, max, skewness, and
        top categorical proportions without relying on DataFrame.describe().
    Inputs:
        df: Cleaned pandas DataFrame.
        num_cols: List of numerical column names.
        cat_cols: List of categorical column names.
    Outputs:
        Dictionary with 'numerical' stats per column and 'categorical' top frequencies.
    """
    num_stats: dict[str, dict[str, float | None]] = {}
    for col in num_cols:
        arr = df[col].dropna().to_numpy(dtype=float)
        if arr.size == 0:
            num_stats[col] = dict.fromkeys(
                ["mean", "variance", "std", "min", "q1", "median", "q3", "max", "iqr", "skew"],
                None,
            )
            continue

        # Explicit NumPy / SciPy estimators for central tendency, dispersion, and shape.
        mu = float(np.mean(arr))
        var = float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0
        sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        q1, q2, q3 = (float(v) for v in np.percentile(arr, PERCENTILES_QUARTILES))
        median = float(np.median(arr))
        iqr = q3 - q1
        skew_val = (
            float(scipy_stats.skew(arr, bias=False))
            if arr.size >= MIN_SAMPLE_FOR_SKEW and sigma > MIN_STD_EPSILON
            else 0.0
        )

        num_stats[col] = {
            "mean": round(mu, ROUND_DECIMALS),
            "variance": round(var, ROUND_DECIMALS),
            "std": round(sigma, ROUND_DECIMALS),
            "min": round(float(np.min(arr)), ROUND_DECIMALS),
            "q1": round(q1, ROUND_DECIMALS),
            "median": round(median, ROUND_DECIMALS),
            "q3": round(q3, ROUND_DECIMALS),
            "max": round(float(np.max(arr)), ROUND_DECIMALS),
            "iqr": round(iqr, ROUND_DECIMALS),
            "skew": round(skew_val, ROUND_DECIMALS),
        }

    cat_stats: dict[str, list[dict[str, Any]]] = {}
    total_rows = len(df)
    for col in cat_cols:
        counts = df[col].dropna().astype(str).value_counts().head(TOP_CATEGORIES_SUMMARY)
        cat_stats[col] = [
            {
                "value": str(label),
                "count": int(cnt),
                "proportion": round(float(cnt / total_rows), ROUND_DECIMALS) if total_rows > 0 else 0.0,
            }
            for label, cnt in counts.items()
        ]

    return {"numerical": num_stats, "categorical": cat_stats}


def compute_correlations(
    df: pd.DataFrame, num_cols: list[str], threshold: float = CORR_THRESHOLD
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute the Pearson correlation matrix with NumPy and filter strong pairs.

    Purpose: Evaluate linear associations r in [-1, 1] using np.corrcoef on pairwise
        valid observations and return pairs satisfying |r| >= threshold.
    Inputs:
        df: Cleaned pandas DataFrame.
        num_cols: List of numerical column names.
        threshold: Minimum absolute Pearson |r| to retain (defaults to CORR_THRESHOLD).
    Outputs:
        Tuple of (corr_matrix, strong_pairs) sorted descending by |r|.
    """
    if len(num_cols) < MIN_SAMPLE_FOR_CORR:
        return pd.DataFrame(), []

    n_cols = len(num_cols)
    matrix = np.full((n_cols, n_cols), np.nan, dtype=float)
    strong_pairs: list[dict[str, Any]] = []

    for i in range(n_cols):
        col_a = num_cols[i]
        arr_a = df[col_a].dropna().to_numpy(dtype=float)
        if arr_a.size >= MIN_SAMPLE_FOR_CORR and float(np.std(arr_a, ddof=1)) > MIN_STD_EPSILON:
            matrix[i, i] = 1.0

        for j in range(i + 1, n_cols):
            col_b = num_cols[j]
            pair = df[[col_a, col_b]].dropna()
            if len(pair) < MIN_SAMPLE_FOR_CORR:
                continue
            x = pair[col_a].to_numpy(dtype=float)
            y = pair[col_b].to_numpy(dtype=float)
            if float(np.std(x, ddof=1)) <= MIN_STD_EPSILON or float(np.std(y, ddof=1)) <= MIN_STD_EPSILON:
                continue

            r_val = float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))
            matrix[i, j] = r_val
            matrix[j, i] = r_val
            if abs(r_val) >= threshold:
                strong_pairs.append(
                    {
                        "feature_x": col_a,
                        "feature_y": col_b,
                        "r": round(r_val, ROUND_DECIMALS),
                    }
                )

    strong_pairs.sort(key=lambda item: abs(item["r"]), reverse=True)
    corr_matrix = pd.DataFrame(matrix, index=num_cols, columns=num_cols)
    return corr_matrix, strong_pairs


def detect_dual_outliers(df: pd.DataFrame, num_cols: list[str]) -> dict[str, dict[str, Any]]:
    """Flag anomalies using both Tukey IQR fences and SciPy Z-score thresholds.

    Purpose: Identify mild/distributional outliers outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
        and extreme deviations where |Z| > Z_SCORE_THRESHOLD.
    Inputs:
        df: Cleaned pandas DataFrame.
        num_cols: List of numerical column names.
    Outputs:
        Dictionary mapping each numerical column to IQR bounds, Z-score counts,
        combined outlier_flag counts/percentages, and maximum |Z|.
    """
    outlier_flags: dict[str, dict[str, Any]] = {}
    for col in num_cols:
        arr = df[col].dropna().to_numpy(dtype=float)
        if arr.size == 0:
            continue

        q1, _, q3 = (float(v) for v in np.percentile(arr, PERCENTILES_QUARTILES))
        iqr = q3 - q1
        lower = q1 - IQR_MULTIPLIER * iqr
        upper = q3 + IQR_MULTIPLIER * iqr
        iqr_mask = (arr < lower) | (arr > upper)

        sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        if arr.size > 1 and sigma > MIN_STD_EPSILON:
            z_scores = np.abs(scipy_stats.zscore(arr, ddof=1))
        else:
            z_scores = np.zeros_like(arr)
        z_mask = z_scores > Z_SCORE_THRESHOLD
        combined_mask = iqr_mask | z_mask

        n_valid = arr.size
        iqr_cnt = int(np.sum(iqr_mask))
        z_cnt = int(np.sum(z_mask))
        comb_cnt = int(np.sum(combined_mask))

        outlier_flags[col] = {
            "iqr_outlier_count": iqr_cnt,
            "iqr_outlier_pct": round((iqr_cnt / n_valid) * PCT_SCALE, PCT_ROUND_DECIMALS),
            "z_outlier_count": z_cnt,
            "z_outlier_pct": round((z_cnt / n_valid) * PCT_SCALE, PCT_ROUND_DECIMALS),
            "combined_outlier_count": comb_cnt,
            "combined_outlier_pct": round((comb_cnt / n_valid) * PCT_SCALE, PCT_ROUND_DECIMALS),
            "lower_bound": round(lower, ROUND_DECIMALS),
            "upper_bound": round(upper, ROUND_DECIMALS),
            "max_abs_z": round(float(np.max(z_scores)), ROUND_DECIMALS),
        }
    return outlier_flags


def build_json_eda(
    cleaning_audit: dict[str, Any],
    univariate_stats: dict[str, dict[str, Any]],
    strong_correlations: list[dict[str, Any]],
    outlier_flags: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the compact, strictly row-free JSON_EDA summary for LLM synthesis.

    Purpose: Bundle structural counts, cleaning audit, univariate metrics, strong
        correlations, and dual outlier flags without including any raw CSV rows.
    Inputs:
        cleaning_audit: Audit dictionary from clean_and_split.
        univariate_stats: Output from compute_univariate_stats.
        strong_correlations: Filtered correlation pairs from compute_correlations.
        outlier_flags: Dual IQR/Z-score output from detect_dual_outliers.
    Outputs:
        JSON-serializable JSON_EDA dictionary.
    """
    return {
        "structural": cleaning_audit["structural"],
        "cleaning_audit": {
            "duplicates_removed": cleaning_audit["duplicates_removed"],
            "rows_with_missing": cleaning_audit["rows_with_missing"],
            "missing_summary": cleaning_audit["missing_summary"],
        },
        "univariate_stats": univariate_stats,
        "strong_correlations": strong_correlations,
        "outlier_flags": outlier_flags,
    }
