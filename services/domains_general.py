"""Data builders for the general Dataset Lab domains.

Healthcare, Agriculture, Finance, Education, Monitoring & Evaluation, Retail.
Each builder returns a *clean* DataFrame with genuine relationships between the
features and the target; ``dataset_generator.inject_issues`` adds the mess.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COUNTIES = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Machakos", "Nyeri"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i:05d}" for i in range(1, n + 1)]


# ---------------------------------------------------------------------------
# Domain builders: each returns a clean DataFrame
# ---------------------------------------------------------------------------

def build_healthcare(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Discharged patients with vitals and history (target: readmitted_30d)."""
    age = rng.integers(18, 90, n)
    bmi = np.round(rng.normal(26, 5, n).clip(15, 50), 1)
    systolic = np.round(rng.normal(120 + (age - 40) * 0.5, 15, n)).clip(85, 210).astype(int)
    glucose = np.round(rng.normal(100 + bmi * 0.8, 25, n)).clip(60, 350).astype(int)
    smoker = rng.choice(["Yes", "No"], n, p=[0.22, 0.78])
    prior_visits = rng.poisson(1.5, n)
    stay = np.round(rng.gamma(2, 2, n) + (age > 65) * 1.5, 1)
    logit = (-6 + 0.03 * age + 0.012 * (systolic - 120) + 0.01 * (glucose - 100)
             + 0.35 * prior_visits + 0.5 * (smoker == "Yes") + 0.1 * stay)
    readmitted = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({
        "patient_id": _ids("P", n),
        "age": age,
        "gender": rng.choice(["Female", "Male"], n),
        "county": rng.choice(COUNTIES, n),
        "bmi": bmi,
        "systolic_bp": systolic,
        "glucose_mg_dl": glucose,
        "smoker": smoker,
        "insurance_type": rng.choice(["SHA", "Private", "Uninsured"], n, p=[0.55, 0.25, 0.20]),
        "prior_visits_12m": prior_visits,
        "length_of_stay_days": stay,
        "readmitted_30d": readmitted,
    })


def build_agriculture(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Smallholder farm seasons with soil, weather and inputs (target: yield_kg_per_acre)."""
    crop = rng.choice(["Maize", "Beans", "Sorghum", "Tea", "Coffee"], n)
    base = pd.Series(crop).map({"Maize": 1800, "Beans": 700, "Sorghum": 1100,
                                "Tea": 2500, "Coffee": 900}).to_numpy()
    rainfall = np.round(rng.normal(900, 250, n).clip(200, 2000))
    temp = np.round(rng.normal(22, 3, n), 1)
    soil = rng.choice(["Loam", "Clay", "Sandy", "Volcanic"], n)
    soil_bonus = pd.Series(soil).map({"Loam": 1.1, "Clay": 0.95, "Sandy": 0.8,
                                      "Volcanic": 1.2}).to_numpy()
    fertilizer = np.round(rng.gamma(3, 15, n), 1)
    irrigation = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    visits = rng.poisson(2, n)
    yield_ = (base * soil_bonus
              * (1 + 0.0004 * (rainfall - 900))
              * (1 + 0.004 * fertilizer)
              * (1 + 0.15 * (irrigation == "Yes"))
              * (1 + 0.03 * visits)
              - 15 * np.abs(temp - 22)
              + rng.normal(0, 150, n))
    return pd.DataFrame({
        "farm_id": _ids("F", n),
        "county": rng.choice(["Nakuru", "Kericho", "Meru", "Bungoma", "Kiambu", "Machakos"], n),
        "crop": crop,
        "farm_size_acres": np.round(rng.gamma(2, 1.5, n), 2),
        "soil_type": soil,
        "rainfall_mm": rainfall,
        "avg_temp_c": temp,
        "fertilizer_kg_per_acre": fertilizer,
        "irrigation": irrigation,
        "extension_visits": visits,
        "yield_kg_per_acre": np.round(yield_.clip(50), 1),
    })


def build_finance(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Microloan borrowers with income and credit data (target: defaulted)."""
    age = rng.integers(20, 70, n)
    employment = rng.choice(["Salaried", "Self-employed", "Casual", "Unemployed"], n,
                            p=[0.4, 0.35, 0.18, 0.07])
    income = np.round(rng.lognormal(10.5, 0.6, n), -2)
    income = np.where(employment == "Unemployed", income * 0.2, income)
    loan = np.round(income * rng.uniform(0.5, 6, n), -2)
    term = rng.choice([3, 6, 12, 24, 36], n)
    credit = rng.normal(600, 80, n).clip(300, 850).astype(int)
    mm_txn = rng.poisson(25, n)
    prev_loans = rng.poisson(1.2, n)
    logit = (-1.0 + 0.4 * (loan / np.maximum(income, 1)) / 3
             - 0.012 * (credit - 600) - 0.02 * mm_txn
             + 1.0 * (employment == "Unemployed") + 0.4 * (employment == "Casual")
             + 0.15 * prev_loans)
    defaulted = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({
        "customer_id": _ids("C", n),
        "age": age,
        "gender": rng.choice(["Female", "Male"], n),
        "education_level": rng.choice(["Primary", "Secondary", "Diploma", "Degree"], n),
        "employment_status": employment,
        "monthly_income_kes": income,
        "loan_amount_kes": loan,
        "loan_term_months": term,
        "credit_score": credit,
        "previous_loans": prev_loans,
        "mobile_money_txn_per_month": mm_txn,
        "defaulted": defaulted,
    })


def build_education(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Students with study habits and background (target: final_score)."""
    study = np.round(rng.gamma(3, 3, n), 1)
    attendance = np.round(rng.beta(8, 2, n), 3)
    prev = np.round(rng.normal(60, 12, n).clip(20, 100), 1)
    internet = rng.choice(["Yes", "No"], n, p=[0.55, 0.45])
    tutoring = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    parent_edu = rng.choice(["No formal", "Primary", "Secondary", "Tertiary"], n)
    parent_bonus = pd.Series(parent_edu).map({"No formal": 0, "Primary": 1.5, "Secondary": 3,
                                              "Tertiary": 5}).to_numpy()
    final = (10 + 0.55 * prev + 0.9 * study + 18 * attendance + parent_bonus
             + 3 * (internet == "Yes") + 4 * (tutoring == "Yes") + rng.normal(0, 6, n))
    return pd.DataFrame({
        "student_id": _ids("S", n),
        "gender": rng.choice(["Female", "Male"], n),
        "school_type": rng.choice(["Public", "Private", "Boarding"], n, p=[0.6, 0.25, 0.15]),
        "county": rng.choice(COUNTIES, n),
        "parental_education": parent_edu,
        "household_income_band": rng.choice(["Low", "Middle", "High"], n, p=[0.5, 0.35, 0.15]),
        "has_internet": internet,
        "tutoring": tutoring,
        "study_hours_per_week": study,
        "attendance_rate": attendance,
        "previous_score": prev,
        "final_score": np.round(final.clip(0, 100), 1),
    })


def build_mne(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Livelihoods programme households, baseline and endline (target: endline income)."""
    participates = rng.choice([1, 0], n, p=[0.5, 0.5])
    months = np.where(participates == 1, rng.integers(1, 25, n), 0)
    sessions = np.where(participates == 1, rng.poisson(6, n), 0)
    baseline = np.round(rng.lognormal(9.2, 0.5, n), -1)
    hh_size = rng.integers(1, 11, n)
    credit = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
    distance = np.round(rng.gamma(2, 3, n), 1)
    endline = (baseline * (1.05 + 0.012 * months + 0.01 * sessions)
               + 1500 * (credit == "Yes") - 120 * distance - 150 * hh_size
               + rng.normal(0, 1200, n))
    return pd.DataFrame({
        "household_id": _ids("H", n),
        "region": rng.choice(["Turkana", "Kitui", "Kilifi", "Garissa", "Siaya", "Baringo"], n),
        "household_size": hh_size,
        "head_gender": rng.choice(["Female", "Male"], n),
        "program_participant": participates,
        "months_in_program": months,
        "training_sessions_attended": sessions,
        "access_to_credit": credit,
        "distance_to_market_km": distance,
        "baseline_monthly_income_kes": baseline,
        "endline_monthly_income_kes": np.round(endline.clip(500), -1),
    })


def build_retail(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Loyalty customers with visit and basket behaviour (target: churned)."""
    visits = rng.poisson(6, n)
    days_since = rng.integers(0, 180, n)
    tier = rng.choice(["Standard", "Silver", "Gold"], n, p=[0.6, 0.3, 0.1])
    complaints = rng.poisson(0.6, n)
    online = np.round(rng.beta(2, 5, n), 2)
    basket = np.round(rng.lognormal(7.5, 0.5, n), -1)
    logit = (-0.5 - 0.25 * visits + 0.018 * days_since + 0.5 * complaints
             - 0.6 * (tier == "Gold") - 0.3 * (tier == "Silver"))
    churned = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({
        "customer_id": _ids("R", n),
        "age": rng.integers(18, 75, n),
        "gender": rng.choice(["Female", "Male"], n),
        "store_location": rng.choice(COUNTIES, n),
        "membership_tier": tier,
        "preferred_payment": rng.choice(["M-Pesa", "Cash", "Card"], n, p=[0.6, 0.25, 0.15]),
        "visits_last_90d": visits,
        "avg_basket_kes": basket,
        "days_since_last_purchase": days_since,
        "online_order_share": online,
        "complaints_last_year": complaints,
        "churned": churned,
    })
