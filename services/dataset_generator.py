"""Synthetic practice-dataset generator.

Each domain template (services/templates_*.py) builds a realistic, *clean*
dataset with genuine relationships between features and the target.
``inject_issues`` then deliberately adds missing values, duplicates, outliers
and messy categories so students have something real to clean. The amount of
mess scales with the chosen difficulty.

Adding a domain: write a builder in domains_general.py or
domains_development.py, then add a DomainTemplate entry to the matching
templates_*.py catalogue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from services.domain_template import DEVELOPMENT, GENERAL, DomainTemplate
from services.templates_development import DEVELOPMENT_TEMPLATES
from services.templates_general import GENERAL_TEMPLATES

__all__ = ["DEVELOPMENT", "GENERAL", "DomainTemplate", "DOMAIN_TEMPLATES", "DOMAINS",
           "DIFFICULTIES", "ROW_OPTIONS", "DIFFICULTY_SETTINGS", "GeneratedDataset",
           "domains_by_category", "inject_issues", "generate_dataset", "to_csv_bytes",
           "dataset_summary", "quality_summary"]

DIFFICULTIES = ["Beginner", "Intermediate", "Advanced"]
ROW_OPTIONS = [100, 500, 1000, 5000]

DOMAIN_TEMPLATES: dict[str, DomainTemplate] = {**GENERAL_TEMPLATES, **DEVELOPMENT_TEMPLATES}
DOMAINS = list(DOMAIN_TEMPLATES)


def domains_by_category() -> dict[str, list[str]]:
    """{"General": [...], "M&E and Development": [...]} in display order."""
    groups: dict[str, list[str]] = {GENERAL: [], DEVELOPMENT: []}
    for name, t in DOMAIN_TEMPLATES.items():
        groups.setdefault(t.category, []).append(name)
    return groups


DIFFICULTY_SETTINGS: dict[str, dict[str, Any]] = {
    "Beginner": {"missing_frac": 0.03, "missing_cols": 2, "dup_frac": 0.02,
                 "outlier_frac": 0.01, "outlier_cols": 1, "messy_categories": False,
                 "string_numbers": False},
    "Intermediate": {"missing_frac": 0.07, "missing_cols": 4, "dup_frac": 0.04,
                     "outlier_frac": 0.02, "outlier_cols": 2, "messy_categories": True,
                     "string_numbers": False},
    "Advanced": {"missing_frac": 0.12, "missing_cols": 6, "dup_frac": 0.06,
                 "outlier_frac": 0.03, "outlier_cols": 3, "messy_categories": True,
                 "string_numbers": True},
}


@dataclass
class GeneratedDataset:
    """A generated dataset plus its template, injected-issue report and requested size."""
    df: pd.DataFrame
    domain: str
    difficulty: str
    template: DomainTemplate
    issues: dict[str, Any]
    n_rows: int  # rows requested (the CSV has a few more because of injected duplicates)

    @property
    def exercises(self) -> list[str]:
        """Suggested exercises; advanced ones are added above Beginner difficulty."""
        ex = list(self.template.exercises)
        if self.difficulty != "Beginner":
            ex += self.template.advanced_exercises
        return ex

    @property
    def learning_objectives(self) -> list[str]:
        """What a learner practises with this dataset (shown in the Dataset Lab)."""
        return list(self.template.learning_objectives)

    @property
    def filename(self) -> str:
        """Download name, e.g. ``healthcare_beginner_500.csv``."""
        slug = self.domain.lower().replace(" & ", "_").replace(" ", "_")
        return f"{slug}_{self.difficulty.lower()}_{self.n_rows}.csv"


def _messy_label(value: str, rng: np.random.Generator) -> str:
    variants = [value.lower(), value.upper(), f" {value}", f"{value} ", value[:1]]
    return variants[rng.integers(len(variants))]


def inject_issues(df: pd.DataFrame, template: DomainTemplate, difficulty: str,
                  rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a messy copy of ``df`` and a report of what was injected."""
    cfg = DIFFICULTY_SETTINGS[difficulty]
    df = df.copy()
    n = len(df)
    # Never damage the id, the target, or constant columns (e.g. survey_round).
    protected = {template.id_column, template.target} | {c for c in df.columns if df[c].nunique() <= 1}
    numeric_cols = [c for c in df.select_dtypes("number").columns if c not in protected]
    cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c not in protected]
    report: dict[str, Any] = {"missing": {}, "outliers": {}, "messy_categories": [],
                              "string_numbers": [], "duplicates": 0}

    # 1. Outliers: extreme values (x5 or negative) in numeric columns.
    candidates = [c for c in numeric_cols if df[c].nunique() > 10]
    for col in map(str, rng.permutation(candidates)[: cfg["outlier_cols"]]):
        k = max(1, int(n * cfg["outlier_frac"]))
        idx = rng.choice(n, k, replace=False)
        df[col] = df[col].astype(float)
        hi = df[col].quantile(0.99)
        extreme = np.where(rng.random(k) < 0.8, hi * rng.uniform(3, 6, k), -abs(hi) * rng.uniform(0.5, 1, k))
        df.loc[df.index[idx], col] = np.round(extreme, 1)
        report["outliers"][col] = int(k)

    # 2. Messy category labels ("Male", "male", " MALE", "M").
    if cfg["messy_categories"]:
        for col in map(str, rng.permutation(cat_cols)[:2]):
            k = max(1, int(n * 0.06))
            idx = rng.choice(n, k, replace=False)
            df.loc[df.index[idx], col] = [_messy_label(str(v), rng) for v in df[col].iloc[idx]]
            report["messy_categories"].append(col)

    # 3. Missing values, spread over numeric and categorical features.
    pool = numeric_cols + cat_cols
    for col in map(str, rng.permutation(pool)[: cfg["missing_cols"]]):
        k = max(1, int(n * cfg["missing_frac"] * rng.uniform(0.6, 1.4)))
        idx = rng.choice(n, k, replace=False)
        if df[col].dtype.kind in "iu":
            df[col] = df[col].astype(float)
        df.loc[df.index[idx], col] = np.nan
        report["missing"][col] = int(k)

    # 4. Numbers stored as text with thousands separators (advanced only).
    if cfg["string_numbers"]:
        money = [c for c in numeric_cols if c.endswith("_kes") or c.endswith("_mm")]
        for col in money[:1]:
            df[col] = df[col].map(lambda v: f"{v:,.0f}" if pd.notna(v) else v)
            report["string_numbers"].append(col)

    # 5. Duplicate rows, appended and shuffled in.
    k = max(1, int(n * cfg["dup_frac"]))
    dups = df.iloc[rng.choice(n, k, replace=False)]
    df = pd.concat([df, dups], ignore_index=True)
    df = df.sample(frac=1, random_state=int(rng.integers(1_000_000))).reset_index(drop=True)
    report["duplicates"] = int(k)
    return df, report


def generate_dataset(domain: str, difficulty: str = "Beginner", n_rows: int = 500,
                     seed: int | None = None) -> GeneratedDataset:
    """Build a clean dataset for ``domain`` and inject difficulty-appropriate data issues."""
    if domain not in DOMAIN_TEMPLATES:
        raise ValueError(f"Unknown domain: {domain}")
    if difficulty not in DIFFICULTY_SETTINGS:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    rng = np.random.default_rng(seed)
    template = DOMAIN_TEMPLATES[domain]
    clean = template.builder(rng, int(n_rows))
    messy, issues = inject_issues(clean, template, difficulty, rng)
    return GeneratedDataset(df=messy, domain=domain, difficulty=difficulty,
                            template=template, issues=issues, n_rows=int(n_rows))


def to_csv_bytes(dataset: GeneratedDataset) -> bytes:
    """CSV in memory (UTF-8). Uploaded to Supabase Storage; never written to local disk."""
    return dataset.df.to_csv(index=False).encode("utf-8")


def dataset_summary(dataset: GeneratedDataset) -> dict[str, Any]:
    """Headline numbers shown above the preview table."""
    df = dataset.df
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_features": int(df.select_dtypes("number").shape[1]),
        "categorical_features": int(df.select_dtypes(exclude="number").shape[1]),
        "target": dataset.template.target,
        "task_type": dataset.template.task_type,
    }


def quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column overview a learner can use as a starting checklist."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(1),
        "unique": df.nunique(),
    })
