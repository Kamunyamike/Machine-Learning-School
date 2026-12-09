"""Data builders for development / M&E domains in the Dataset Lab.

Domains: Baseline Survey, Midline Survey, Endline Survey, Food Security,
Livelihoods, WASH, Maternal Health.

Each builder returns a *clean* DataFrame with realistic relationships; the
generic ``dataset_generator.inject_issues`` adds the mess afterwards.

Linked survey rounds
--------------------
Baseline, Midline and Endline are three rounds of ONE household panel. The
first number drawn from the generator seeds the panel, so **using the same seed
in the Dataset Lab gives the same households across all three rounds**. Each
follow-up round loses some households (attrition) and adds replacements, just
like a real evaluation, so learners can practise merges and difference-in-
differences impact estimation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ASAL_COUNTIES = ["Turkana", "Marsabit", "Isiolo", "Garissa", "Kitui", "Makueni", "Kilifi", "Baringo"]
EDUCATION = ["No formal", "Primary", "Secondary", "Tertiary"]
ROUNDS = {"Baseline": 0, "Midline": 1, "Endline": 2}
ROUND_START = {"Baseline": "2024-03-01", "Midline": "2025-03-01", "Endline": "2026-03-01"}
ATTRITION = {"Baseline": 0.0, "Midline": 0.06, "Endline": 0.11}
# Programme effect on log income by round (treatment group only) and common time trend.
TREATMENT_EFFECT = {"Baseline": 0.0, "Midline": 0.09, "Endline": 0.20}
TIME_TREND = {"Baseline": 0.0, "Midline": 0.03, "Endline": 0.06}
# WFP Food Consumption Score weights.
FCS_WEIGHTS = {"days_cereals_tubers": 2, "days_pulses": 3, "days_vegetables": 1, "days_fruits": 1,
               "days_meat_fish_eggs": 4, "days_milk_dairy": 4, "days_sugar": 0.5, "days_oil_fats": 0.5}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _ids(prefix: str, n: int, start: int = 1) -> list[str]:
    return [f"{prefix}{i:05d}" for i in range(start, start + n)]


def _dates(rng: np.random.Generator, start: str, n: int, span_days: int = 45) -> list[str]:
    base = pd.Timestamp(start)
    return [(base + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d")
            for d in rng.integers(0, span_days, n)]


# ---------------------------------------------------------------------------
# Household panel shared by the three survey rounds
# ---------------------------------------------------------------------------

def _panel(panel_seed: int, n: int) -> pd.DataFrame:
    """Fixed household characteristics for a pool of ~1.25n households."""
    pool = int(np.ceil(n * 1.25)) + 5
    rng = np.random.default_rng(panel_seed)
    county = rng.choice(ASAL_COUNTIES, pool)
    edu = rng.choice(EDUCATION, pool, p=[0.3, 0.4, 0.25, 0.05])
    capacity = rng.normal(0, 1, pool)  # unobserved: drives income and adoption
    return pd.DataFrame({
        "household_id": _ids("HH", pool),
        "county": county,
        "treatment_group": np.where(rng.random(pool) < 0.5, "Treatment", "Comparison"),
        "head_gender": rng.choice(["Female", "Male"], pool, p=[0.38, 0.62]),
        "head_age_baseline": rng.integers(19, 78, pool),
        "head_education": edu,
        "household_size": rng.integers(1, 12, pool),
        "livestock_tlu": np.round(rng.gamma(1.6, 2.5, pool), 1),
        "land_acres": np.round(rng.gamma(1.5, 1.2, pool), 2),
        "distance_to_market_km": np.round(rng.gamma(2, 4, pool), 1),
        "_capacity": capacity,
        "_edu_score": pd.Series(edu).map({e: i for i, e in enumerate(EDUCATION)}).to_numpy(),
        "_base_log_income": rng.normal(9.15, 0.45, pool) + 0.25 * capacity,
    })


def _round_households(panel: pd.DataFrame, n: int, round_name: str,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Households interviewed this round: first n at baseline, then attrition + replacements."""
    core = panel.iloc[:n]
    if round_name == "Baseline":
        return core.copy()
    keep = core.sample(frac=1 - ATTRITION[round_name], random_state=int(rng.integers(1e9)))
    replacements = panel.iloc[n:].head(n - len(keep))
    return pd.concat([keep, replacements]).sort_values("household_id").copy()


def _build_survey_round(rng: np.random.Generator, n: int, round_name: str) -> pd.DataFrame:
    panel_seed = int(rng.integers(2**32))        # identical across rounds for the same seed
    panel = _panel(panel_seed, n)
    r = np.random.default_rng([panel_seed, ROUNDS[round_name]])
    hh = _round_households(panel, n, round_name, r)
    m = len(hh)
    treated = (hh["treatment_group"] == "Treatment").to_numpy()

    sessions = np.zeros(m, dtype=int)
    if round_name != "Baseline":
        months = 12 if round_name == "Midline" else 24
        sessions = np.where(treated, r.poisson(0.35 * months * _sigmoid(hh["_capacity"].to_numpy() + 0.5)), 0)
    adoption_logit = -2.2 + 0.18 * sessions + 0.35 * hh["_edu_score"].to_numpy() + 0.5 * hh["_capacity"].to_numpy()
    adopted = (r.random(m) < _sigmoid(adoption_logit)).astype(int) if round_name != "Baseline" else None

    log_income = (hh["_base_log_income"].to_numpy() + TIME_TREND[round_name]
                  + TREATMENT_EFFECT[round_name] * treated
                  + (0.08 * adopted if adopted is not None else 0)
                  - 0.012 * hh["distance_to_market_km"].to_numpy()
                  + r.normal(0, 0.18, m))
    income = np.round(np.exp(log_income), -1)
    fcs = np.clip(37 + 9 * (log_income - 8.6) + 1.2 * hh["livestock_tlu"].to_numpy()
                  - 0.8 * hh["household_size"].to_numpy() + r.normal(0, 7, m), 0, 112)
    rcsi = np.clip(np.round(30 - 0.35 * fcs + r.normal(0, 5, m)), 0, 56).astype(int)

    df = pd.DataFrame({
        "household_id": hh["household_id"].to_numpy(),
        "survey_round": round_name,
        "interview_date": _dates(r, ROUND_START[round_name], m),
        "enumerator_id": r.choice([f"ENUM{i:02d}" for i in range(1, 13)], m),
        "county": hh["county"].to_numpy(),
        "treatment_group": hh["treatment_group"].to_numpy(),
        "head_gender": hh["head_gender"].to_numpy(),
        "head_age": hh["head_age_baseline"].to_numpy() + ROUNDS[round_name],
        "head_education": hh["head_education"].to_numpy(),
        "household_size": np.clip(hh["household_size"].to_numpy()
                                  + r.integers(-1, 2, m) * (round_name != "Baseline"), 1, None),
        "livestock_tlu": hh["livestock_tlu"].to_numpy(),
        "land_acres": hh["land_acres"].to_numpy(),
        "distance_to_market_km": hh["distance_to_market_km"].to_numpy(),
        "meals_per_day": np.clip(np.round(1 + fcs / 40 + r.normal(0, 0.4, m)), 1, 3).astype(int),
        "reduced_coping_index": rcsi,
        "has_savings": np.where(r.random(m) < _sigmoid(log_income - 9.3), "Yes", "No"),
        "monthly_income_kes": income,
    })
    if round_name == "Baseline":
        df["food_insecure"] = (fcs <= 35).astype(int)
    else:
        df["months_since_baseline"] = 12 if round_name == "Midline" else 24
        df["training_sessions_attended"] = sessions
        df["received_inputs"] = np.where(treated & (r.random(m) < 0.8), "Yes", "No")
        df["adopted_improved_practices"] = adopted
        df["food_consumption_score"] = np.round(fcs, 1)
    if round_name == "Midline":  # target last for readability
        df["adopted_improved_practices"] = df.pop("adopted_improved_practices")
    if round_name == "Endline":
        df["monthly_income_kes"] = df.pop("monthly_income_kes")
    return df


def build_baseline(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Baseline round of the linked household panel (target: food_insecure)."""
    return _build_survey_round(rng, n, "Baseline")


def build_midline(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Midline round (12 months) of the linked panel (target: adopted_improved_practices)."""
    return _build_survey_round(rng, n, "Midline")


def build_endline(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Endline round (24 months) of the linked panel (target: monthly_income_kes)."""
    return _build_survey_round(rng, n, "Endline")


# ---------------------------------------------------------------------------
# Food security
# ---------------------------------------------------------------------------

def build_food_security(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Household food-group frequencies with the WFP FCS category as target."""
    zone = rng.choice(["Pastoral", "Agro-pastoral", "Mixed farming", "Marginal mixed farming", "Urban"],
                      n, p=[0.25, 0.2, 0.25, 0.15, 0.15])
    zone_bonus = pd.Series(zone).map({"Pastoral": -0.4, "Agro-pastoral": -0.2, "Mixed farming": 0.3,
                                      "Marginal mixed farming": -0.1, "Urban": 0.2}).to_numpy()
    income = np.round(rng.lognormal(9.2, 0.55, n), -1)
    access = 0.9 * (np.log(income) - 9.2) + zone_bonus + rng.normal(0, 0.6, n)  # latent food access

    def days(mean: float, slope: float) -> np.ndarray:
        """Days (0-7) a food group was eaten, rising with household food access."""
        return np.clip(np.round(mean + slope * access + rng.normal(0, 1.1, n)), 0, 7).astype(int)

    groups = {
        "days_cereals_tubers": days(6.0, 0.6), "days_pulses": days(1.9, 1.0),
        "days_vegetables": days(2.6, 1.1), "days_fruits": days(0.7, 0.8),
        "days_meat_fish_eggs": days(0.7, 1.0), "days_milk_dairy": days(1.7, 1.2),
        "days_sugar": days(4.5, 0.8), "days_oil_fats": days(4.8, 0.9),
    }
    pastoral = zone == "Pastoral"
    groups["days_milk_dairy"] = np.where(pastoral, np.clip(groups["days_milk_dairy"] + 2, 0, 7),
                                         groups["days_milk_dairy"])
    fcs = sum(FCS_WEIGHTS[k] * v for k, v in groups.items())
    category = np.where(fcs <= 21, "Poor", np.where(fcs <= 35, "Borderline", "Acceptable"))
    return pd.DataFrame({
        "household_id": _ids("FS", n),
        "county": rng.choice(ASAL_COUNTIES, n),
        "livelihood_zone": zone,
        "head_gender": rng.choice(["Female", "Male"], n, p=[0.4, 0.6]),
        "household_size": rng.integers(1, 12, n),
        "monthly_income_kes": income,
        **groups,
        "reduced_coping_index": np.clip(np.round(22 - 6 * access + rng.normal(0, 5, n)), 0, 56).astype(int),
        "received_food_aid": np.where(rng.random(n) < _sigmoid(-0.8 - access), "Yes", "No"),
        "fcs_category": category,
    })


# ---------------------------------------------------------------------------
# Livelihoods
# ---------------------------------------------------------------------------

def build_livelihoods(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Household livelihood strategies, assets and shocks (target: monthly income)."""
    main = rng.choice(["Pastoralism", "Agro-pastoralism", "Crop farming", "Casual labour",
                       "Petty trade", "Salaried employment"], n, p=[0.22, 0.18, 0.25, 0.15, 0.12, 0.08])
    base = pd.Series(main).map({"Pastoralism": 9.0, "Agro-pastoralism": 9.1, "Crop farming": 9.1,
                                "Casual labour": 8.9, "Petty trade": 9.3,
                                "Salaried employment": 9.9}).to_numpy()
    sources = rng.integers(1, 5, n)
    tlu = np.round(np.where(np.isin(main, ["Pastoralism", "Agro-pastoralism"]),
                            rng.gamma(2.5, 3, n), rng.gamma(0.8, 1.5, n)), 1)
    savings = rng.choice(["Yes", "No"], n, p=[0.42, 0.58])
    credit = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    remit = rng.choice(["Yes", "No"], n, p=[0.25, 0.75])
    drought = rng.choice(["Yes", "No"], n, p=[0.45, 0.55])
    edu = rng.choice(EDUCATION, n, p=[0.3, 0.4, 0.25, 0.05])
    edu_score = pd.Series(edu).map({e: i for i, e in enumerate(EDUCATION)}).to_numpy()
    distance = np.round(rng.gamma(2, 4, n), 1)
    log_income = (base + 0.12 * sources + 0.03 * tlu + 0.15 * (savings == "Yes")
                  + 0.12 * (credit == "Yes") + 0.2 * (remit == "Yes") - 0.18 * (drought == "Yes")
                  + 0.08 * edu_score - 0.01 * distance + rng.normal(0, 0.3, n))
    return pd.DataFrame({
        "household_id": _ids("LV", n),
        "county": rng.choice(ASAL_COUNTIES, n),
        "main_livelihood": main,
        "head_education": edu,
        "household_size": rng.integers(1, 12, n),
        "income_sources_count": sources,
        "livestock_tlu": tlu,
        "land_acres_cultivated": np.round(np.where(main == "Crop farming", rng.gamma(2, 1.2, n),
                                                   rng.gamma(0.7, 0.8, n)), 2),
        "savings_group_member": savings,
        "access_to_credit": credit,
        "receives_remittances": remit,
        "drought_affected_last_year": drought,
        "distance_to_market_km": distance,
        "monthly_income_kes": np.round(np.exp(log_income), -1),
    })


# ---------------------------------------------------------------------------
# WASH
# ---------------------------------------------------------------------------

def build_wash(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Water, sanitation and hygiene survey (target: child diarrhoea in the last 2 weeks)."""
    setting = rng.choice(["Rural", "Peri-urban", "Urban"], n, p=[0.55, 0.25, 0.2])
    source = np.where(
        setting == "Urban",
        rng.choice(["Piped into dwelling", "Public tap", "Water vendor", "Borehole"], n, p=[0.45, 0.3, 0.15, 0.1]),
        rng.choice(["Public tap", "Borehole", "Protected well", "Unprotected well", "Surface water",
                    "Water vendor"], n, p=[0.15, 0.25, 0.15, 0.15, 0.2, 0.1]))
    improved = ~np.isin(source, ["Unprotected well", "Surface water"])
    treatment = rng.choice(["Boiling", "Chlorination", "Filtration", "No treatment"], n,
                           p=[0.3, 0.15, 0.1, 0.45])
    sanitation = rng.choice(["Flush toilet", "VIP latrine", "Pit latrine with slab",
                             "Pit latrine without slab", "Open defecation"], n,
                            p=[0.15, 0.15, 0.3, 0.25, 0.15])
    improved_san = np.isin(sanitation, ["Flush toilet", "VIP latrine", "Pit latrine with slab"])
    station = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    soap = np.where(station == "Yes", rng.choice(["Yes", "No"], n, p=[0.7, 0.3]), "No")
    minutes = np.round(np.where(source == "Piped into dwelling", 0, rng.gamma(2, 15, n)))
    logit = (-0.9 - 0.6 * improved - 0.5 * (treatment != "No treatment") - 0.6 * improved_san
             - 0.7 * (soap == "Yes") + 0.25 * (sanitation == "Open defecation") + 0.006 * minutes)
    return pd.DataFrame({
        "household_id": _ids("WS", n),
        "county": rng.choice(["Nairobi", "Kisumu", "Kilifi", "Turkana", "Kitui", "Mandera", "Nakuru"], n),
        "setting": setting,
        "water_source": source,
        "minutes_to_water_round_trip": minutes,
        "liters_per_person_day": np.round(np.clip(rng.normal(14, 6, n) + 6 * (source == "Piped into dwelling")
                                                  - minutes / 20, 2, None), 1),
        "water_treatment": treatment,
        "sanitation_facility": sanitation,
        "shared_facility": np.where(sanitation == "Open defecation", "No",
                                    rng.choice(["Yes", "No"], n, p=[0.35, 0.65])),
        "handwashing_station": station,
        "soap_available": soap,
        "children_under5": rng.integers(1, 5, n),
        "caregiver_education": rng.choice(EDUCATION, n, p=[0.25, 0.4, 0.3, 0.05]),
        "child_diarrhoea_2wks": (rng.random(n) < _sigmoid(logit)).astype(int),
    })


# ---------------------------------------------------------------------------
# Maternal health
# ---------------------------------------------------------------------------

def build_maternal_health(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Antenatal care and delivery survey (target: facility_delivery)."""
    age = rng.integers(15, 50, n)
    parity = np.clip(np.round((age - 15) / 6 + rng.normal(0, 1.2, n)), 0, 10).astype(int)
    wealth = rng.choice(["Poorest", "Poorer", "Middle", "Richer", "Richest"], n)
    wealth_score = pd.Series(wealth).map({"Poorest": 0, "Poorer": 1, "Middle": 2, "Richer": 3,
                                          "Richest": 4}).to_numpy()
    edu = rng.choice(EDUCATION, n, p=[0.15, 0.4, 0.35, 0.1])
    edu_score = pd.Series(edu).map({e: i for i, e in enumerate(EDUCATION)}).to_numpy()
    distance = np.round(rng.gamma(1.8, 4, n), 1)
    anc = np.clip(rng.poisson(2.5 + 0.4 * wealth_score + 0.3 * edu_score - 0.05 * distance), 0, 12)
    first_trim = np.where(anc == 0, "No ANC",
                          rng.choice(["First", "Second", "Third"], n, p=[0.35, 0.5, 0.15]))
    insurance = rng.choice(["SHA", "Private", "Uninsured"], n, p=[0.5, 0.1, 0.4])
    logit = (-0.6 + 0.35 * anc + 0.3 * wealth_score + 0.25 * edu_score - 0.08 * distance
             + 0.5 * (insurance != "Uninsured") - 0.15 * parity)
    return pd.DataFrame({
        "woman_id": _ids("MH", n),
        "county": rng.choice(["Nairobi", "Kakamega", "Kisumu", "Turkana", "Wajir", "Kilifi", "Nyeri"], n),
        "residence": rng.choice(["Rural", "Urban"], n, p=[0.65, 0.35]),
        "age": age,
        "parity": parity,
        "marital_status": rng.choice(["Married", "Single", "Divorced/Separated", "Widowed"], n,
                                     p=[0.7, 0.18, 0.08, 0.04]),
        "education": edu,
        "wealth_quintile": wealth,
        "health_insurance": insurance,
        "distance_to_facility_km": distance,
        "anc_visits": anc,
        "first_anc_trimester": first_trim,
        "owns_mobile_phone": rng.choice(["Yes", "No"], n, p=[0.78, 0.22]),
        "facility_delivery": (rng.random(n) < _sigmoid(logit)).astype(int),
    })
