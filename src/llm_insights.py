"""Stage 06: Structured LLM insight synthesis via Google Gemini and .env configuration.

Purpose: Send the strictly row-free JSON_EDA summary to Gemini at low temperature
    with response_mime_type='application/json', retrying transient 503/429 overload
    errors across fallback models with deterministic local fallback synthesis.
Inputs: JSON_EDA dictionary and optional API key or model override.
Outputs: Validated JSON_REPORT dictionary with 'status' ('ok' or 'fallback').
"""

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from src.config import (
    LLM_FALLBACK_MODELS,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_RETRY_DELAY,
    LLM_TEMPERATURE,
)

load_dotenv(override=True)

_TRANSIENT_MARKERS: tuple[str, ...] = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")
_RETRIABLE_MODEL_MARKERS: tuple[str, ...] = ("404", "NOT_FOUND")


class KeyPattern(BaseModel):
    """Schema for an individual analytical pattern backed by quantitative evidence."""

    title: str = Field(..., description="Short descriptive title for the pattern.")
    finding: str = Field(..., description="Plain-English explanation of the pattern.")
    metric_evidence: str = Field(..., description="Exact metric values cited from JSON_EDA.")


class InsightReport(BaseModel):
    """Strict output schema for Stage 06 structured JSON synthesis."""

    executive_summary: str = Field(..., description="High-level dataset and domain synthesis.")
    key_patterns: list[KeyPattern] = Field(
        ..., description="Significant correlations, distributions, or group disparities."
    )
    data_quality_and_outliers: list[str] = Field(
        ..., description="Assessment of missing values, duplicates, and IQR/Z-score anomalies."
    )
    recommendations: list[str] = Field(
        ..., description="Actionable analytical, data-engineering, or business next steps."
    )


def get_api_key_status() -> tuple[bool, str]:
    """Check whether a non-placeholder GEMINI_API_KEY is available from .env.

    Purpose: Provide a non-sensitive readiness flag for the Stage 07 sidebar badge.
    Inputs: None (reloads .env and checks GEMINI_API_KEY).
    Outputs:
        Tuple of (is_loaded, status_message) without exposing the secret key.
    """
    load_dotenv(override=True)
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key in {"your_key_here", "your_api_key_here"}:
        return False, "GEMINI_API_KEY missing or placeholder in .env"
    return True, "API Key loaded from .env"


def _is_transient_error(exc: Exception) -> bool:
    """Return True when an exception indicates a transient 503/429 overload spike."""
    upper_msg = str(exc).upper()
    return any(marker in upper_msg for marker in _TRANSIENT_MARKERS)


def _is_model_not_found(exc: Exception) -> bool:
    """Return True when an exception indicates an unavailable/retired model ID (404)."""
    upper_msg = str(exc).upper()
    return any(marker in upper_msg for marker in _RETRIABLE_MODEL_MARKERS)


def _build_model_candidates(primary_model: str | None) -> list[str]:
    """Assemble deduplicated ordered list of primary and fallback Gemini models."""
    selected = (primary_model if primary_model is not None else os.getenv("GEMINI_MODEL")) or LLM_MODEL
    candidates: list[str] = []
    for item in [selected, *LLM_FALLBACK_MODELS]:
        cleaned = (item or "").strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates


def _fallback_report(json_eda: dict[str, Any], reason: str) -> dict[str, Any]:
    """Build a deterministic, data-driven local report directly from JSON_EDA.

    Purpose: Provide clean executive insights from computed NumPy/SciPy statistics
        whenever Gemini is unreachable, overloaded (503/429), or misconfigured.
    Inputs:
        json_eda: Compact aggregate EDA dictionary from Stage 03.
        reason: Internal failure context stored in 'error' (never exposed as executive summary).
    Outputs:
        Schema-valid JSON_REPORT dictionary with status='fallback'.
    """
    struct = json_eda.get("structural", {})
    n_rows = struct.get("n", 0)
    k_cols = struct.get("k", 0)
    k_num = struct.get("k_num", 0)
    k_cat = struct.get("k_cat", 0)

    audit = json_eda.get("cleaning_audit", {})
    dups = audit.get("duplicates_removed", 0)
    rows_missing = audit.get("rows_with_missing", 0)
    missing_summary = audit.get("missing_summary", {})
    missing_cols = [
        f"{col} ({meta.get('missing_pct', 0.0)}%)"
        for col, meta in missing_summary.items()
        if meta.get("has_missing")
    ]

    correlations = json_eda.get("strong_correlations", [])
    outliers = json_eda.get("outlier_flags", {})
    top_outlier_col = None
    top_outlier_pct = 0.0
    for col, meta in outliers.items():
        pct = float(meta.get("combined_outlier_pct", meta.get("iqr_outlier_pct", 0.0)))
        if pct >= top_outlier_pct:
            top_outlier_pct = pct
            top_outlier_col = col

    summary_parts = [
        f"Dataset contains {n_rows} cleaned rows across {k_cols} columns ({k_num} numerical, {k_cat} categorical)."
    ]
    if correlations:
        top_corr = correlations[0]
        summary_parts.append(
            f"Strongest linear relationship is {top_corr['feature_x']} vs {top_corr['feature_y']} (r = {top_corr['r']})."
        )
    else:
        summary_parts.append("No numerical pairs exceeded the strong correlation threshold.")
    if top_outlier_col is not None:
        summary_parts.append(
            f"Highest anomaly rate appears in {top_outlier_col} ({top_outlier_pct}% combined IQR/Z-score outliers)."
        )

    key_patterns: list[dict[str, str]] = []
    for pair in correlations[:3]:
        r_val = float(pair["r"])
        direction = "positive" if r_val >= 0 else "negative"
        key_patterns.append(
            {
                "title": f"{pair['feature_x']} vs {pair['feature_y']}",
                "finding": f"Strong {direction} linear association detected between {pair['feature_x']} and {pair['feature_y']}.",
                "metric_evidence": f"Pearson r = {pair['r']} (r^2 = {round(r_val ** 2, 4)})",
            }
        )
    if not key_patterns:
        key_patterns.append(
            {
                "title": "Independent Numerical Features",
                "finding": "Numerical columns show low pairwise linear correlation under the active cutoff.",
                "metric_evidence": f"{k_num} numerical features analyzed; 0 pairs >= threshold.",
            }
        )

    dq_notes: list[str] = [
        f"Deduplication removed {dups} exact duplicate rows; {rows_missing} rows contain at least one missing value."
    ]
    if missing_cols:
        dq_notes.append("Columns with missing values: " + ", ".join(missing_cols) + ".")
    else:
        dq_notes.append("All columns are 100% complete with zero missing values.")

    outlier_notes = [
        f"{col}: {meta.get('combined_outlier_count', 0)} flagged ({meta.get('combined_outlier_pct', 0.0)}% combined; "
        f"IQR bounds [{meta.get('lower_bound')}, {meta.get('upper_bound')}])"
        for col, meta in outliers.items()
        if meta.get("combined_outlier_count", 0) > 0
    ]
    if outlier_notes:
        dq_notes.extend(outlier_notes)
    elif outliers:
        dq_notes.append("No IQR or |Z| > 3.0 outliers detected across numerical columns.")

    recommendations = [
        "Verify flagged outlier records against domain thresholds before fitting linear or distance-based models.",
        "Apply targeted median/mode imputation or missingness indicators for incomplete features if modeling downstream.",
        "Re-run Gemini synthesis once API capacity normalizes to enrich these deterministic metrics with narrative context.",
    ]

    return {
        "status": "fallback",
        "error": reason,
        "executive_summary": " ".join(summary_parts),
        "key_patterns": key_patterns,
        "data_quality_and_outliers": dq_notes,
        "recommendations": recommendations,
    }


def generate_ai_insights(
    json_eda: dict[str, Any],
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Stage 06 — Synthesize structured insights from JSON_EDA with retry and fallback.

    Purpose: Query Gemini at LLM_TEMPERATURE using strict JSON schema enforcement,
        retrying transient 503 (UNAVAILABLE) and 429 (RESOURCE_EXHAUSTED) spikes across
        LLM_FALLBACK_MODELS with exponential backoff (LLM_RETRY_DELAY * 2**attempt).
        Falls back to a local data-driven statistical report if all attempts fail.
    Inputs:
        json_eda: Compact, row-free EDA summary produced by build_json_eda.
        api_key: Optional explicit API key override (defaults to GEMINI_API_KEY in .env).
        model: Optional primary model override (defaults to GEMINI_MODEL or LLM_MODEL).
    Outputs:
        Validated dictionary conforming to InsightReport plus 'status' ('ok' or 'fallback').
    """
    load_dotenv(override=True)
    resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key or resolved_key in {"your_key_here", "your_api_key_here"}:
        return _fallback_report(json_eda, "GEMINI_API_KEY is missing or still set to a placeholder in .env.")

    prompt = (
        "You are a Principal Data Scientist. Analyze ONLY the following aggregated JSON_EDA "
        "summary (no raw rows exist) and return a factual JSON object matching the schema. "
        "Cite exact numbers from JSON_EDA in metric_evidence and avoid inventing facts.\n\n"
        f"JSON_EDA:\n{json.dumps(json_eda, indent=2)}"
    )

    model_candidates = _build_model_candidates(model)
    last_error = "Temporary LLM service overload."

    for model_idx, candidate_model in enumerate(model_candidates):
        for attempt in range(LLM_MAX_RETRIES):
            try:
                client = genai.Client(api_key=resolved_key)
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=LLM_TEMPERATURE,
                        response_mime_type="application/json",
                        response_schema=InsightReport,
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    return _fallback_report(json_eda, "Gemini returned an empty response.")

                parsed = json.loads(raw_text)
                validated = InsightReport.model_validate(parsed)
                report = validated.model_dump()
                report["status"] = "ok"
                report["model"] = candidate_model
                return report
            except (json.JSONDecodeError, ValidationError) as exc:
                return _fallback_report(json_eda, f"Malformed structured JSON from LLM: {exc}")
            except Exception as exc:
                last_error = str(exc)
                if _is_transient_error(exc):
                    has_more_attempts = attempt < LLM_MAX_RETRIES - 1 or model_idx < len(model_candidates) - 1
                    if has_more_attempts:
                        time.sleep(LLM_RETRY_DELAY * (2**attempt))
                    continue
                if _is_model_not_found(exc) and model_idx < len(model_candidates) - 1:
                    break
                return _fallback_report(json_eda, f"LLM API request failed: {exc}")

    return _fallback_report(json_eda, f"All Gemini models unavailable after retries: {last_error}")


# Preserve Stage 06 structured alias used by main.py and existing tests.
generate_structured_insights = generate_ai_insights
