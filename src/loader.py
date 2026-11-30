"""Stages 01 & 02: CSV ingestion, schema validation, deduplication, and type cleaning.

Purpose: Safely load raw tabular CSV datasets and prepare clean DataFrames with
    explicit structural and missingness audit metadata.
Inputs: CSV file path or file-like upload stream.
Outputs: Cleaned pandas DataFrame and structured cleaning_audit dictionary.
"""

from pathlib import Path
from typing import IO, Any

import pandas as pd

from src.config import PCT_ROUND_DECIMALS, PCT_SCALE


def load_csv(file: str | Path | IO[bytes] | IO[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stage 01 — Load CSV into a DataFrame and validate non-empty dimensions.

    Purpose: Ingest tabular CSV data safely and capture initial structural counts (n, k).
    Inputs:
        file: Local CSV path (str/Path) or file-like stream from an uploader.
    Outputs:
        Tuple of (raw_df, initial_shape) where initial_shape holds 'n_raw' and 'k_raw'.
    """
    if hasattr(file, "seek"):
        file.seek(0)
    df = pd.read_csv(file)
    if df.empty or df.shape[1] == 0:
        raise ValueError("Uploaded CSV is empty or contains no columns.")
    return df, {"n_raw": int(df.shape[0]), "k_raw": int(df.shape[1])}


def _coerce_numeric_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Coerce object/string columns containing valid numeric values without data loss.

    Purpose: Recover numeric features encoded as strings (e.g., whitespace-padded numbers).
    Inputs:
        df: Input DataFrame to inspect.
    Outputs:
        Tuple of (updated_df, coerced_columns) listing columns converted to numeric dtype.
    """
    updated = df.copy()
    coerced_cols: list[str] = []
    for col in updated.select_dtypes(exclude="number").columns:
        # Skip booleans so logical flags remain categorical rather than numeric.
        if pd.api.types.is_bool_dtype(updated[col]):
            continue
        stripped = updated[col].astype("string").str.strip()
        non_empty = stripped.replace("", pd.NA).dropna()
        if non_empty.empty:
            continue
        parsed = pd.to_numeric(non_empty, errors="coerce")
        if parsed.notna().all():
            updated[col] = pd.to_numeric(stripped.replace("", pd.NA), errors="coerce")
            coerced_cols.append(str(col))
    return updated, coerced_cols


def clean_and_split(
    df: pd.DataFrame,
    initial_shape: dict[str, int] | None = None,
    impute_missing: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 02 — Deduplicate, coerce types, flag/impute nulls, and split features.

    Purpose: Produce an analysis-ready DataFrame and an auditable cleaning summary.
    Inputs:
        df: Raw DataFrame from Stage 01.
        initial_shape: Optional raw counts {'n_raw', 'k_raw'} from load_csv.
        impute_missing: If True, fills numeric nulls with median and categorical with mode;
            if False (default), preserves observed distributions and flags missingness.
    Outputs:
        Tuple of (clean_df, cleaning_audit) containing structural counts (n, k, k_num, k_cat),
        duplicate counts, coerced columns, and per-column missingness flags.
    """
    raw_rows = initial_shape["n_raw"] if initial_shape else int(df.shape[0])
    raw_cols = initial_shape["k_raw"] if initial_shape else int(df.shape[1])

    dedup_df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = int(len(df) - len(dedup_df))

    clean_df, coerced_cols = _coerce_numeric_columns(dedup_df)
    num_cols = [str(c) for c in clean_df.select_dtypes(include="number").columns]
    cat_cols = [str(c) for c in clean_df.select_dtypes(exclude="number").columns]

    n_rows = int(clean_df.shape[0])
    rows_with_missing = int(clean_df.isna().any(axis=1).sum())
    missing_summary: dict[str, dict[str, Any]] = {}
    for col in clean_df.columns:
        miss_count = int(clean_df[col].isna().sum())
        miss_pct = (
            round((miss_count / n_rows) * PCT_SCALE, PCT_ROUND_DECIMALS) if n_rows > 0 else 0.0
        )
        missing_summary[str(col)] = {
            "missing_count": miss_count,
            "missing_pct": float(miss_pct),
            "has_missing": miss_count > 0,
        }

    imputed_cols: list[str] = []
    if impute_missing:
        for col in num_cols:
            if clean_df[col].isna().any() and clean_df[col].dropna().shape[0] > 0:
                clean_df[col] = clean_df[col].fillna(clean_df[col].median())
                imputed_cols.append(col)
        for col in cat_cols:
            if clean_df[col].isna().any():
                modes = clean_df[col].dropna().mode()
                fill_val = modes.iloc[0] if not modes.empty else "Missing"
                clean_df[col] = clean_df[col].fillna(fill_val)
                imputed_cols.append(col)

    cleaning_audit: dict[str, Any] = {
        "initial_shape": {"n_raw": raw_rows, "k_raw": raw_cols},
        "structural": {
            "n": n_rows,
            "k": int(clean_df.shape[1]),
            "k_num": len(num_cols),
            "k_cat": len(cat_cols),
        },
        "duplicates_removed": duplicates_removed,
        "coerced_numeric_columns": coerced_cols,
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "rows_with_missing": rows_with_missing,
        "missing_summary": missing_summary,
        "imputed_columns": imputed_cols,
    }
    return clean_df, cleaning_audit


def load_and_clean(
    file: str | Path | IO[bytes] | IO[str], impute_missing: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Stages 01 and 02 sequentially on a CSV file or upload stream.

    Purpose: Convenience entry point combining load_csv and clean_and_split.
    Inputs:
        file: Local CSV path or file-like upload object.
        impute_missing: Whether to impute missing values after flagging them.
    Outputs:
        Tuple of (clean_df, cleaning_audit).
    """
    raw_df, initial_shape = load_csv(file)
    return clean_and_split(raw_df, initial_shape=initial_shape, impute_missing=impute_missing)
