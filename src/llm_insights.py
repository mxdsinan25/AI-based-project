"""Stage 06: Structured LLM insight synthesis via Google Gemini and .env configuration.

Purpose: Send the strictly row-free JSON_EDA summary to Gemini at low temperature
    with response_mime_type='application/json' and return a validated JSON_REPORT.
Inputs: JSON_EDA dictionary and optional model override.
Outputs: Validated JSON_REPORT dictionary with safe fallback on key/network/JSON errors.
"""

import json
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from src.config import LLM_MODEL, LLM_TEMPERATURE

load_dotenv(override=True)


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
    if not key or key == "your_key_here" or key == "your_api_key_here":
        return False, "GEMINI_API_KEY missing or placeholder in .env"
    return True, "API Key loaded from .env"


def _fallback_report(reason: str) -> dict[str, Any]:
    """Return a schema-valid fallback report when LLM synthesis cannot complete.

    Purpose: Prevent UI or pipeline crashes on missing keys, network failures, or bad JSON.
    Inputs:
        reason: Human-readable explanation of the failure condition.
    Outputs:
        Fallback JSON_REPORT dictionary matching InsightReport keys plus status='fallback'.
    """
    return {
        "status": "fallback",
        "error": reason,
        "executive_summary": f"Automated AI synthesis unavailable: {reason}",
        "key_patterns": [
            {
                "title": "Deterministic EDA Complete",
                "finding": "Statistical summaries, correlations, and outlier flags were computed locally.",
                "metric_evidence": "Inspect the tabs and charts above for exact NumPy/SciPy metrics.",
            }
        ],
        "data_quality_and_outliers": [
            "Review the Data Quality & Outliers tab for exact missingness and IQR/Z-score counts."
        ],
        "recommendations": [
            "Configure a valid GEMINI_API_KEY in .env and re-run synthesis to generate AI recommendations."
        ],
    }


def generate_structured_insights(
    json_eda: dict[str, Any],
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Stage 06 — Synthesize structured plain-English insights from compact JSON_EDA.

    Purpose: Query Gemini at LLM_TEMPERATURE using strict JSON schema enforcement,
        never sending raw CSV rows, and return a validated JSON_REPORT dictionary.
    Inputs:
        json_eda: Compact, row-free EDA summary produced by build_json_eda.
        api_key: Optional explicit API key override (defaults to GEMINI_API_KEY in .env).
        model: Optional model override (defaults to GEMINI_MODEL in .env or LLM_MODEL).
    Outputs:
        Validated dictionary conforming to InsightReport plus 'status' ('ok' or 'fallback').
    """
    load_dotenv(override=True)
    resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key or resolved_key in {"your_key_here", "your_api_key_here"}:
        return _fallback_report("GEMINI_API_KEY is missing or still set to a placeholder in .env.")

    resolved_model = (model if model is not None else os.getenv("GEMINI_MODEL") or LLM_MODEL).strip()
    resolved_model = resolved_model or LLM_MODEL

    prompt = (
        "You are a Principal Data Scientist. Analyze ONLY the following aggregated JSON_EDA "
        "summary (no raw rows exist) and return a factual JSON object matching the schema. "
        "Cite exact numbers from JSON_EDA in metric_evidence and avoid inventing facts.\n\n"
        f"JSON_EDA:\n{json.dumps(json_eda, indent=2)}"
    )

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=LLM_TEMPERATURE,
                response_mime_type="application/json",
                response_schema=InsightReport,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            return _fallback_report("Gemini returned an empty response.")

        parsed = json.loads(raw_text)
        validated = InsightReport.model_validate(parsed)
        report = validated.model_dump()
        report["status"] = "ok"
        report["model"] = resolved_model
        return report
    except (json.JSONDecodeError, ValidationError) as exc:
        return _fallback_report(f"Malformed structured JSON from LLM: {exc}")
    except Exception as exc:
        return _fallback_report(f"LLM API request failed: {exc}")
