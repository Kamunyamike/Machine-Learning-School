"""Read and profile a learner's own dataset (CSV, Excel or Parquet).

The profile is a JSON-serialisable dict that drives the Dataset Workspace page
and is passed to the AI Instructor as teaching context (see dataset_mentor.py).
Profiling is deterministic and runs entirely in pandas.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = {".csv": "csv", ".txt": "csv", ".xlsx": "excel", ".xlsm": "excel",
                        ".parquet": "parquet", ".pq": "parquet"}
MAX_BYTES = 25 * 1024 * 1024
MAX_ROWS = 500_000
MAX_PROFILE_COLUMNS = 80
SAMPLE_ROWS = 5
# Words that suggest a column is the thing to predict. Strong hints outrank weak ones.
STRONG_TARGET_HINTS = ("target", "label", "outcome", "class", "churn", "default", "readmit", "survived",
                       "fraud", "insecure", "delivery", "diarrh", "category", "diagnosis", "y")
WEAK_TARGET_HINTS = ("price", "income", "score", "yield", "status", "result", "sales", "revenue")
COORDINATES = {"x", "y", "z"}
ID_HINTS = ("id", "uuid", "code", "key", "number", "no")
DATE_PATTERN = re.compile(r"^\s*(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})")
BOOL_VALUES = {"0", "1", "yes", "no", "true", "false", "y", "n", "t", "f"}


class DatasetError(ValueError):
    """The uploaded file could not be read as a dataset. Message is learner-friendly."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def file_format(filename: str) -> str:
    """'csv' | 'excel' | 'parquet' from the file extension."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetError("Upload a CSV, Excel (.xlsx) or Parquet file.")
    return SUPPORTED_EXTENSIONS[ext]


def read_dataset(filename: str, data: bytes) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame. Raises DatasetError with a clear message."""
    if len(data) > MAX_BYTES:
        raise DatasetError("The file is larger than 25 MB. Upload a sample of your data instead.")
    if not data:
        raise DatasetError("The file is empty.")
    fmt = file_format(filename)
    try:
        if fmt == "csv":
            df = _read_csv(data)
        elif fmt == "excel":
            df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
        else:
            df = pd.read_parquet(io.BytesIO(data))
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Could not read {filename}: {exc}") from exc
    df.columns = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    if df.empty or df.shape[1] == 0:
        raise DatasetError("The file has no rows or no columns.")
    if len(df) > MAX_ROWS:
        df = df.head(MAX_ROWS)
    return df


def _read_csv(data: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.StringIO(text), sep=None, engine="python")


# ---------------------------------------------------------------------------
# Column inference
# ---------------------------------------------------------------------------

def _numeric_text_share(s: pd.Series) -> float:
    cleaned = s.dropna().astype(str).str.replace(",", "", regex=False).str.strip()
    if cleaned.empty:
        return 0.0
    return float(pd.to_numeric(cleaned, errors="coerce").notna().mean())


def _date_share(s: pd.Series) -> float:
    values = s.dropna().astype(str).head(200)
    if values.empty or not values.str.match(DATE_PATTERN).mean() > 0.8:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(pd.to_datetime(values, errors="coerce", format="mixed").notna().mean())


def infer_kind(name: str, s: pd.Series) -> str:
    """numeric | categorical | boolean | datetime | text | identifier."""
    non_null = s.dropna()
    n_unique = non_null.nunique()
    lname = name.lower()
    if pd.api.types.is_bool_dtype(s) or (
            0 < n_unique <= 2 and {str(v).strip().lower() for v in non_null.unique()} <= BOOL_VALUES):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    looks_like_id = any(lname == h or lname.endswith("_" + h) or lname.endswith(h) and len(lname) > len(h)
                        for h in ID_HINTS)
    if pd.api.types.is_numeric_dtype(s):
        if looks_like_id and n_unique >= 0.9 * len(non_null) and pd.api.types.is_integer_dtype(s):
            return "identifier"
        return "numeric"
    if _date_share(s) > 0.9:
        return "datetime"
    if _numeric_text_share(s) > 0.9:
        return "numeric_text"
    if looks_like_id and len(non_null) and n_unique >= 0.9 * len(non_null):
        return "identifier"  # duplicate rows can repeat a few ids
    if len(non_null) and n_unique >= 0.95 * len(non_null):
        avg_len = non_null.astype(str).str.len().mean()
        return "identifier" if avg_len <= 16 else "text"
    return "categorical"


def _iqr_outliers(x: pd.Series) -> int:
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return 0
    return int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())


def _round(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def profile_column(name: str, s: pd.Series) -> dict[str, Any]:
    """Profile of one column (all values JSON-serialisable)."""
    n = len(s)
    missing = int(s.isna().sum())
    kind = infer_kind(name, s)
    non_null = s.dropna()
    col: dict[str, Any] = {
        "name": name, "dtype": str(s.dtype), "kind": kind,
        "missing": missing, "missing_pct": round(100 * missing / n, 1) if n else 0.0,
        "unique": int(non_null.nunique()),
        "examples": [str(v)[:40] for v in non_null.drop_duplicates().head(3)],
    }
    numeric = None
    if kind == "numeric":
        numeric = pd.to_numeric(s, errors="coerce").dropna()
    elif kind == "numeric_text":
        numeric = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce").dropna()
    if numeric is not None and len(numeric):
        col["stats"] = {k: _round(v) for k, v in {
            "mean": numeric.mean(), "std": numeric.std(), "min": numeric.min(),
            "q1": numeric.quantile(0.25), "median": numeric.median(), "q3": numeric.quantile(0.75),
            "max": numeric.max(), "skew": numeric.skew() if len(numeric) > 2 else 0.0}.items()}
        col["outliers"] = _iqr_outliers(numeric)
    if kind in ("categorical", "boolean"):
        top = non_null.astype(str).str.strip().value_counts().head(6)
        col["top_values"] = [[str(k)[:40], int(v)] for k, v in top.items()]
        stripped = non_null.astype(str).str.strip().str.lower().nunique()
        col["inconsistent_labels"] = stripped < col["unique"]
    return col


# ---------------------------------------------------------------------------
# Dataset profile
# ---------------------------------------------------------------------------

def _hint_strength(name: str) -> float:
    lname = name.lower()

    def hit(h: str) -> bool:
        return lname == h or lname.startswith(h + "_") or lname.endswith("_" + h) or (len(h) > 3 and h in lname)

    if any(hit(h) for h in STRONG_TARGET_HINTS):
        return 2.0
    return 1.0 if any(hit(h) for h in WEAK_TARGET_HINTS) else 0.0


def _target_candidates(columns: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Up to three likely target columns, best first (name hints, position, binary-ness)."""
    usable = [c for c in columns if c["kind"] in ("numeric", "categorical", "boolean", "numeric_text")
              and c["unique"] > 1]
    names = {c["name"].lower() for c in columns}
    scored = []
    for position, c in enumerate(usable):
        score = _hint_strength(c["name"])
        if c["name"].lower() in COORDINATES and len(names & COORDINATES) >= 2:  # x, y, z: measurements, not outcomes
            continue
        reason = "name suggests an outcome" if score else ""
        if position == len(usable) - 1:
            score += 1.5
            reason = reason or "last column (a common convention for the target)"
        if c["kind"] == "boolean":
            score += 0.5
        if score:
            task = ("regression" if c["kind"] in ("numeric", "numeric_text") and c["unique"] > 15
                    else "classification")
            scored.append((score, -position, {"column": c["name"], "task": task, "reason": reason}))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [c for _, _, c in scored[:3]]


def _warnings(profile: dict[str, Any]) -> list[str]:
    notes = []
    if profile["duplicate_rows"]:
        notes.append(f"{profile['duplicate_rows']} duplicate rows")
    for c in profile["column_profiles"]:
        if c["missing_pct"] >= 30:
            notes.append(f"{c['name']}: {c['missing_pct']}% missing")
        if c["kind"] == "numeric_text":
            notes.append(f"{c['name']}: numbers stored as text")
        if c.get("inconsistent_labels"):
            notes.append(f"{c['name']}: inconsistent category labels (case or spaces)")
        if c["kind"] == "categorical" and c["unique"] > 50:
            notes.append(f"{c['name']}: high cardinality ({c['unique']} values)")
        if c.get("outliers", 0) and c["outliers"] >= max(3, 0.01 * profile["rows"]):
            notes.append(f"{c['name']}: {c['outliers']} potential outliers (IQR rule)")
        if c["unique"] <= 1:
            notes.append(f"{c['name']}: constant column")
    return notes[:15]


def _profiled_columns(df: pd.DataFrame) -> list[Any]:
    """At most MAX_PROFILE_COLUMNS columns: the first ones, plus the last column and any column whose name
    suggests an outcome, because wide files usually put the target last."""
    cols = list(df.columns)
    if len(cols) <= MAX_PROFILE_COLUMNS:
        return cols
    keep = [c for c in cols[MAX_PROFILE_COLUMNS:] if _hint_strength(str(c)) >= 2][:5]
    if cols[-1] not in keep:
        keep.append(cols[-1])
    return cols[:MAX_PROFILE_COLUMNS - len(keep)] + keep


def profile_dataset(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Full, JSON-serialisable profile of a dataset."""
    columns = [profile_column(str(c), df[c]) for c in _profiled_columns(df)]
    by_kind: dict[str, list[str]] = {}
    for c in columns:
        by_kind.setdefault(c["kind"], []).append(c["name"])
    sample = df.head(SAMPLE_ROWS).astype(object).where(df.head(SAMPLE_ROWS).notna(), None)
    profile: dict[str, Any] = {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "profiled_columns": len(columns),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": round(100 * float(df.isna().mean().mean()), 1),
        "column_profiles": columns,
        "columns_by_kind": by_kind,
        "sample_rows": [{str(k): (None if v is None else str(v)[:40]) for k, v in row.items()}
                        for row in sample.to_dict(orient="records")],
    }
    profile["target_candidates"] = _target_candidates(columns)
    profile["warnings"] = _warnings(profile)
    return profile


def columns_of_kind(profile: dict[str, Any], *kinds: str) -> list[dict[str, Any]]:
    """Column profiles whose kind is one of ``kinds``."""
    return [c for c in profile["column_profiles"] if c["kind"] in kinds]


def to_prompt_context(profile: dict[str, Any], max_chars: int = 7000) -> str:
    """Compact, LLM-friendly text: overview, every column, sample rows, targets, warnings."""
    lines = [f"File: {profile['name']}  ({profile['rows']:,} rows x {profile['columns']} columns)",
             f"Duplicate rows: {profile['duplicate_rows']}  |  Missing cells: {profile['missing_cells']:,} "
             f"({profile['missing_pct']}%)", "", "Columns (name | kind | dtype | missing | unique | summary):"]
    for c in profile["column_profiles"]:
        if "stats" in c:
            st_ = c["stats"]
            summary = f"min {st_['min']}, median {st_['median']}, max {st_['max']}, outliers {c.get('outliers', 0)}"
        elif "top_values" in c:
            summary = "top: " + ", ".join(f"{v} ({n})" for v, n in c["top_values"][:4])
        else:
            summary = "e.g. " + ", ".join(c["examples"])
        lines.append(f"- {c['name']} | {c['kind']} | {c['dtype']} | {c['missing_pct']}% | {c['unique']} | {summary}")
    if profile["columns"] > profile["profiled_columns"]:
        lines.append(f"- ... {profile['columns'] - profile['profiled_columns']} more columns not shown")
    lines += ["", "Sample rows (CSV):"]
    if profile["sample_rows"]:
        keys = list(profile["sample_rows"][0])
        lines.append(",".join(keys))
        for row in profile["sample_rows"]:
            lines.append(",".join("" if row[k] is None else str(row[k]).replace(",", ";") for k in keys))
    if profile["target_candidates"]:
        lines += ["", "Likely target columns: " + "; ".join(
            f"{t['column']} ({t['task']}, {t['reason']})" for t in profile["target_candidates"])]
    if profile["warnings"]:
        lines += ["", "Data quality notes: " + "; ".join(profile["warnings"])]
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + "\n[... profile truncated ...]"


def read_options(filename: str, data: bytes | None) -> str:
    """Extra pd.read_csv arguments that reproduce how the app read this file (separator, encoding)."""
    if file_format(filename) != "csv" or not data:
        return ""
    opts = []
    try:
        dialect = csv.Sniffer().sniff(data[:4096].decode("utf-8", errors="ignore"), delimiters=",;\t|")
        if dialect.delimiter != ",":
            opts.append(f"sep={dialect.delimiter!r}")
    except csv.Error:
        pass
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError:
        opts.append("encoding='latin-1'")
    return "".join(f", {o}" for o in opts)


def load_code(filename: str, data: bytes | None = None) -> str:
    """The pandas line a learner uses to load this file in their notebook."""
    fmt = file_format(filename)
    fn = {"csv": "read_csv", "excel": "read_excel", "parquet": "read_parquet"}[fmt]
    return f"df = pd.{fn}('{filename}'{read_options(filename, data)})"
