"""Dataset Lab templates: M&E and development domains.

Builders live in services/domains_development.py. Baseline, Midline and Endline
are three rounds of one linked household panel (same seed → same households).
"""

from __future__ import annotations

from services import domains_development as dev
from services.domain_template import DEVELOPMENT, DomainTemplate

DEVELOPMENT_TEMPLATES: dict[str, DomainTemplate] = {
    "Baseline Survey": DomainTemplate(
        category=DEVELOPMENT,
        title="Resilience Programme: Baseline Household Survey",
        builder=dev.build_baseline,
        id_column="household_id",
        target="food_insecure",
        task_type="classification",
        project="Profile households, check treatment/comparison balance, and predict food insecurity",
        learning_objectives=[
            "Parse and validate survey interview dates",
            "Run a treatment/comparison balance check",
            "Assess data quality by enumerator",
            "Predict a binary food-insecurity indicator",
        ],
        description=(
            "Round 1 of a 3-round evaluation of a resilience programme in arid and semi-arid "
            "counties, collected before the programme started. Households were assigned to "
            "Treatment or Comparison groups. Use the SAME seed for Midline and Endline to get "
            "the same households in later rounds."
        ),
        exercises=[
            "Parse `interview_date` as a date and check every interview falls in the baseline window.",
            "Remove duplicate household records. How many were there?",
            "Balance check: compare mean income, household size and livestock between Treatment and Comparison.",
            "Which enumerator has the most missing values? Why does that matter for data quality?",
            "Train a Logistic Regression to predict `food_insecure` and report recall.",
        ],
        advanced_exercises=[
            "Run t-tests for the balance check. Is randomisation convincing?",
            "Is `reduced_coping_index` a fair predictor of `food_insecure`, or is it a near-proxy for the outcome?",
        ],
    ),
    "Midline Survey": DomainTemplate(
        category=DEVELOPMENT,
        title="Resilience Programme: Midline Survey (12 months)",
        builder=dev.build_midline,
        id_column="household_id",
        target="adopted_improved_practices",
        task_type="classification",
        project="Predict which households adopt the improved practices taught by the programme",
        learning_objectives=[
            "Merge survey rounds on a household identifier",
            "Measure and test attrition between rounds",
            "Model programme adoption from participation data",
        ],
        description=(
            "Round 2, one year after the programme began. Some baseline households could not be "
            "re-interviewed (attrition) and replacement households were added. Treatment "
            "households attended training sessions and received inputs."
        ),
        exercises=[
            "Merge with the Baseline dataset (same seed) on `household_id`. How many households were lost?",
            "Compare attrition rates between Treatment and Comparison. Is attrition random?",
            "Plot adoption rate against `training_sessions_attended`.",
            "Train a classifier for `adopted_improved_practices`. Which features matter most?",
            "Write two sentences for a programme manager on what drives adoption.",
        ],
        advanced_exercises=[
            "Why is `training_sessions_attended` always 0 in the Comparison group? What does that mean for your model?",
            "Build an attrition flag and test whether baseline characteristics predict dropping out.",
        ],
    ),
    "Endline Survey": DomainTemplate(
        category=DEVELOPMENT,
        title="Resilience Programme: Endline Survey (24 months)",
        builder=dev.build_endline,
        id_column="household_id",
        target="monthly_income_kes",
        task_type="regression",
        project="Estimate programme impact on household income with difference-in-differences",
        learning_objectives=[
            "Merge baseline and endline panels",
            "Estimate programme impact with difference-in-differences",
            "State an impact finding together with its limitations",
        ],
        description=(
            "Round 3, two years after the programme began. Combine it with the Baseline round "
            "(same seed) to estimate the programme's effect on monthly income."
        ),
        exercises=[
            "Clean income: convert to numbers, handle missing values and investigate outliers.",
            "Merge with Baseline on `household_id` and compute each household's income change.",
            "Difference-in-differences: (Treatment change) − (Comparison change). What is the impact?",
            "Fit a regression of endline income on treatment, baseline income and household characteristics.",
            "Write a 3-sentence impact finding with its main limitation.",
        ],
        advanced_exercises=[
            "Estimate DiD as a regression with an interaction term (treatment × round) using stacked rounds.",
            "Check whether the impact differs for female-headed households.",
        ],
    ),
    "Food Security": DomainTemplate(
        category=DEVELOPMENT,
        title="Household Food Consumption Score (FCS)",
        builder=dev.build_food_security,
        id_column="household_id",
        target="fcs_category",
        task_type="classification",
        project="Compute the Food Consumption Score and predict households' food-security category",
        learning_objectives=[
            "Compute the WFP Food Consumption Score from food-group frequencies",
            "Recognise target leakage from features that define the label",
            "Train and evaluate a multiclass classifier",
        ],
        description=(
            "A food-security assessment recorded how many days in the past week each household "
            "ate eight food groups, plus coping strategies and food-aid receipt. The target is "
            "the WFP FCS category: Poor, Borderline or Acceptable (multiclass)."
        ),
        exercises=[
            "Compute FCS = 2·cereals + 3·pulses + 1·vegetables + 1·fruits + 4·meat + 4·dairy + 0.5·sugar + 0.5·oil.",
            "Check your FCS reproduces `fcs_category` (Poor ≤21, Borderline ≤35, Acceptable >35).",
            "Compare FCS categories across `livelihood_zone` with a stacked bar chart.",
            "Build a model that predicts `fcs_category` WITHOUT the eight food-group columns. Why remove them?",
            "Report a confusion matrix: which categories get confused most?",
        ],
        advanced_exercises=[
            "Handle the class imbalance (few Poor households) and compare macro-F1 before and after.",
            "How strongly does `reduced_coping_index` agree with FCS? Plot and interpret.",
        ],
    ),
    "Livelihoods": DomainTemplate(
        category=DEVELOPMENT,
        title="Household Livelihoods & Income",
        builder=dev.build_livelihoods,
        id_column="household_id",
        target="monthly_income_kes",
        task_type="regression",
        project="Predict household income from livelihood strategy, assets and shocks",
        learning_objectives=[
            "Handle a skewed income variable with a log transform",
            "Compare outcomes across livelihood strategies",
            "Interpret regression coefficients for shocks and assets",
        ],
        description=(
            "A livelihoods survey captured each household's main livelihood, number of income "
            "sources, livestock (TLU), land, savings, credit, remittances and drought exposure."
        ),
        exercises=[
            "Inspect `monthly_income_kes`: is it skewed? Try a log transform and compare histograms.",
            "Compare median income by `main_livelihood`.",
            "One-hot encode categorical features and fit a Linear Regression.",
            "Interpret the coefficient for `drought_affected_last_year`.",
            "Which three factors are most associated with higher income?",
        ],
        advanced_exercises=[
            "Model log(income) instead of income. How does the interpretation of coefficients change?",
            "Use Lasso to find the smallest set of strong predictors.",
        ],
    ),
    "WASH": DomainTemplate(
        category=DEVELOPMENT,
        title="Water, Sanitation & Hygiene and Child Diarrhoea",
        builder=dev.build_wash,
        id_column="household_id",
        target="child_diarrhoea_2wks",
        task_type="classification",
        project="Identify WASH factors linked to child diarrhoea in the last two weeks",
        learning_objectives=[
            "Build improved water and sanitation indicators from categorical responses",
            "Compare disease prevalence across groups",
            "Interpret logistic regression odds ratios and their limits",
        ],
        description=(
            "A WASH household survey recorded water source, distance to water, treatment, "
            "sanitation facility, handwashing and soap, and whether a child under five had "
            "diarrhoea in the last two weeks."
        ),
        exercises=[
            "Create `improved_water_source` and `improved_sanitation` flags using JMP-style categories.",
            "Compare diarrhoea prevalence for households with vs without soap at the handwashing station.",
            "Investigate `minutes_to_water_round_trip` for outliers.",
            "Train a Logistic Regression and report the odds ratios for each WASH factor.",
            "Recommend one WASH intervention based on your results.",
        ],
        advanced_exercises=[
            "Why is association not causation here? Name two possible confounders.",
            "Tune the classification threshold to catch 80% of diarrhoea cases.",
        ],
    ),
    "Maternal Health": DomainTemplate(
        category=DEVELOPMENT,
        title="Antenatal Care & Facility Delivery",
        builder=dev.build_maternal_health,
        id_column="woman_id",
        target="facility_delivery",
        task_type="classification",
        project="Predict facility delivery from antenatal care, distance and household factors",
        learning_objectives=[
            "Encode an ordinal wealth variable",
            "Relate service use (ANC visits) to an outcome visually",
            "Check whether a model performs equally well for rural and urban groups",
        ],
        description=(
            "A maternal-health survey of women with a recent birth recorded antenatal care (ANC) "
            "visits, timing of first ANC, distance to the nearest facility, insurance, education "
            "and wealth quintile."
        ),
        exercises=[
            "Encode `wealth_quintile` as an ordered variable (Poorest = 0 … Richest = 4).",
            "Plot facility-delivery rate by number of ANC visits.",
            "Check `distance_to_facility_km` for outliers and decide how to treat them.",
            "Train a classifier for `facility_delivery` and report precision and recall.",
            "Which modifiable factor would you target first? Justify with your model.",
        ],
        advanced_exercises=[
            "Compare model performance for rural vs urban women. Is the model equally good for both?",
            "Calculate the share of women with 4+ ANC visits (a common programme indicator) by county.",
        ],
    ),
}
