"""Tests for the synthetic dataset generator."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from services import dataset_generator as dg

ALL_COMBOS = [(d, diff) for d in dg.DOMAINS for diff in dg.DIFFICULTIES]


def test_all_required_domains_present():
    assert set(dg.DOMAINS) == {"Healthcare", "Agriculture", "Finance", "Education", "Retail",
                               "Monitoring & Evaluation", "Baseline Survey", "Midline Survey",
                               "Endline Survey", "Food Security", "Livelihoods", "WASH",
                               "Maternal Health"}
    assert dg.ROW_OPTIONS == [100, 500, 1000, 5000]
    groups = dg.domains_by_category()
    assert set(groups) == {dg.GENERAL, dg.DEVELOPMENT}
    assert "WASH" in groups[dg.DEVELOPMENT] and "Retail" in groups[dg.GENERAL]


@pytest.mark.parametrize("domain,difficulty", ALL_COMBOS)
def test_dataset_has_practice_problems(domain, difficulty):
    ds = dg.generate_dataset(domain, difficulty, 500, seed=42)
    df, t = ds.df, ds.template

    assert len(df) > 500                          # requested rows + injected duplicates
    assert df.duplicated().sum() >= 1             # duplicates
    assert df.isna().sum().sum() > 0              # missing values
    assert ds.issues["outliers"]                  # outliers were injected
    assert df.select_dtypes(exclude="number").shape[1] >= 2  # categorical features

    assert t.target in df.columns                 # target variable
    assert df[t.target].notna().all()             # target is never blanked out
    assert t.id_column in df.columns
    assert t.project and t.description and len(ds.exercises) >= 5
    assert len(ds.learning_objectives) >= 3


@pytest.mark.parametrize("n", dg.ROW_OPTIONS)
def test_row_options(n):
    ds = dg.generate_dataset("Finance", "Beginner", n, seed=1)
    assert ds.n_rows == n
    assert n < len(ds.df) <= int(n * 1.1) + 1


def test_reproducible_with_seed():
    a = dg.generate_dataset("Agriculture", "Advanced", 100, seed=7).df
    b = dg.generate_dataset("Agriculture", "Advanced", 100, seed=7).df
    c = dg.generate_dataset("Agriculture", "Advanced", 100, seed=8).df
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_difficulty_increases_mess():
    missing = {d: dg.generate_dataset("Education", d, 1000, seed=3).df.isna().sum().sum()
               for d in dg.DIFFICULTIES}
    assert missing["Beginner"] < missing["Intermediate"] < missing["Advanced"]


def test_messy_categories_only_above_beginner():
    assert dg.generate_dataset("Retail", "Beginner", 500, seed=2).issues["messy_categories"] == []
    adv = dg.generate_dataset("Retail", "Advanced", 500, seed=2)
    assert adv.issues["messy_categories"]
    assert adv.issues["string_numbers"]          # e.g. "1,360" stored as text


@pytest.mark.parametrize("domain", dg.DOMAINS)
def test_targets_are_well_formed(domain):
    ds = dg.generate_dataset(domain, "Beginner", 1000, seed=5)
    target = ds.df[ds.template.target]
    if ds.template.task_type == "classification":
        classes = set(target.unique())
        assert classes in ({0, 1}, {"Poor", "Borderline", "Acceptable"}), classes
        assert target.value_counts(normalize=True).min() > 0.02  # every class is learnable
    else:
        assert pd.api.types.is_numeric_dtype(target) and target.nunique() > 50


# ---------------------------------------------------------------------------
# M&E and development domains
# ---------------------------------------------------------------------------

def test_survey_rounds_are_a_linked_panel():
    rounds = {r: dg.generate_dataset(f"{r} Survey", "Beginner", 500, seed=42).df.drop_duplicates()
              for r in ("Baseline", "Midline", "Endline")}
    ids = {r: set(df["household_id"]) for r, df in rounds.items()}
    # Same seed → same households, minus attrition, plus replacements.
    assert 0.80 < len(ids["Baseline"] & ids["Endline"]) / len(ids["Baseline"]) < 0.95
    assert len(ids["Baseline"] & ids["Midline"]) > len(ids["Baseline"] & ids["Endline"])
    assert ids["Endline"] - ids["Baseline"]  # replacement households exist
    base = rounds["Baseline"].drop_duplicates("household_id").set_index("household_id")
    end = rounds["Endline"].drop_duplicates("household_id").set_index("household_id")
    common = sorted(ids["Baseline"] & ids["Endline"])
    for col in ("county", "treatment_group"):  # fixed household traits match across rounds
        both = base.loc[common, col].notna() & end.loc[common, col].notna()
        assert (base.loc[common, col][both] == end.loc[common, col][both]).all()
    # A different seed gives a different panel.
    other = dg.generate_dataset("Endline Survey", "Beginner", 500, seed=43).df.dropna(subset=["county"])
    pairs = lambda df: set(zip(df["household_id"], df["county"]))  # noqa: E731
    assert len(pairs(other) & pairs(rounds["Endline"].dropna(subset=["county"]))) < 0.5 * len(pairs(other))


def test_difference_in_differences_recovers_positive_impact():
    base = dg.generate_dataset("Baseline Survey", "Beginner", 5000, seed=7).df
    end = dg.generate_dataset("Endline Survey", "Beginner", 5000, seed=7).df
    cols = ["household_id", "treatment_group", "monthly_income_kes"]
    b = base[cols].dropna().drop_duplicates("household_id")
    e = end[["household_id", "monthly_income_kes"]].dropna().drop_duplicates("household_id")
    m = b.merge(e, on="household_id", suffixes=("_base", "_end"))
    for c in ("monthly_income_kes_base", "monthly_income_kes_end"):  # drop injected outliers
        m = m[(m[c] > 0) & (m[c] < m[c].quantile(0.99))]
    change = (m["monthly_income_kes_end"] - m["monthly_income_kes_base"]).groupby(m["treatment_group"]).mean()
    assert change["Treatment"] - change["Comparison"] > 500


def test_survey_rounds_have_dates_and_round_specific_columns():
    base = dg.generate_dataset("Baseline Survey", "Beginner", 100, seed=1).df
    mid = dg.generate_dataset("Midline Survey", "Beginner", 100, seed=1).df
    assert pd.to_datetime(base["interview_date"].dropna()).dt.year.eq(2024).all()
    assert "training_sessions_attended" in mid and "training_sessions_attended" not in base
    assert (mid.loc[mid["treatment_group"] == "Comparison", "training_sessions_attended"].dropna() == 0).all()
    assert base["survey_round"].eq("Baseline").all()  # constant columns are never damaged


def test_food_security_target_follows_wfp_fcs():
    df = dg.generate_dataset("Food Security", "Beginner", 2000, seed=3).df.dropna()
    from services.domains_development import FCS_WEIGHTS
    fcs = sum(w * df[c] for c, w in FCS_WEIGHTS.items())
    expected = pd.cut(fcs, [-1, 21, 35, 200], labels=["Poor", "Borderline", "Acceptable"]).astype(str)
    clean = df[[c for c in FCS_WEIGHTS]].le(7).all(axis=1)  # ignore injected outliers
    assert (expected[clean] == df.loc[clean, "fcs_category"]).mean() > 0.99


@pytest.mark.parametrize("domain,expected_cols", [
    ("WASH", {"water_source", "sanitation_facility", "handwashing_station", "child_diarrhoea_2wks"}),
    ("Maternal Health", {"anc_visits", "wealth_quintile", "distance_to_facility_km", "facility_delivery"}),
    ("Livelihoods", {"main_livelihood", "livestock_tlu", "savings_group_member", "monthly_income_kes"}),
])
def test_development_domain_columns(domain, expected_cols):
    assert expected_cols <= set(dg.generate_dataset(domain, "Beginner", 100, seed=2).df.columns)


def test_csv_roundtrip_keeps_categories():
    """Category values must survive CSV (e.g. no literal 'None' that pandas reads as NaN)."""
    for domain in dg.DOMAINS:
        ds = dg.generate_dataset(domain, "Beginner", 500, seed=11)
        back = pd.read_csv(io.StringIO(ds.df.to_csv(index=False)))
        assert back.isna().sum().sum() == ds.df.isna().sum().sum(), domain


def test_csv_bytes_in_memory(tmp_path, monkeypatch):
    """CSV is produced in memory for Supabase Storage. Nothing touches local disk."""
    monkeypatch.chdir(tmp_path)
    ds = dg.generate_dataset("Healthcare", "Intermediate", 100, seed=1)
    data = dg.to_csv_bytes(ds)
    assert isinstance(data, bytes)
    assert len(pd.read_csv(io.BytesIO(data))) == len(ds.df)
    assert ds.filename == "healthcare_intermediate_100.csv"
    assert list(tmp_path.iterdir()) == []


def test_summaries():
    ds = dg.generate_dataset("Monitoring & Evaluation", "Beginner", 100, seed=4)
    s = dg.dataset_summary(ds)
    assert s["rows"] == len(ds.df) and s["target"] == "endline_monthly_income_kes"
    assert s["duplicate_rows"] >= 1 and s["missing_cells"] > 0
    q = dg.quality_summary(ds.df)
    assert list(q.columns) == ["dtype", "missing", "missing_%", "unique"]
    assert ds.filename == "monitoring_evaluation_beginner_100.csv"


@pytest.mark.parametrize("kwargs", [{"domain": "Space"}, {"domain": "Retail", "difficulty": "Easy"}])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        dg.generate_dataset(**kwargs)
