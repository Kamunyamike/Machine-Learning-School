"""Dataset Lab templates: General domains."""

from __future__ import annotations

from services import domains_general as gen
from services.domain_template import DEVELOPMENT, DomainTemplate

GENERAL_TEMPLATES: dict[str, DomainTemplate] = {
    "Healthcare": DomainTemplate(
        title="Hospital Readmission Risk",
        builder=gen.build_healthcare,
        id_column="patient_id",
        target="readmitted_30d",
        task_type="classification",
        project="Predict which patients will be readmitted within 30 days",
        learning_objectives=[
            "Detect and impute missing clinical measurements",
            "Spot medically impossible outliers in vital signs",
            "Train and evaluate a classifier on an imbalanced outcome using precision and recall",
        ],
        description=(
            "A county referral hospital wants to know which discharged patients are likely "
            "to be readmitted within 30 days, so nurses can schedule follow-up calls. Each "
            "row is one discharged patient with vitals, history and insurance details."
        ),
        exercises=[
            "Find and handle the missing values. Which columns are affected, and why did you choose your strategy?",
            "Identify and remove duplicate patient records.",
            "Plot `systolic_bp` and `glucose_mg_dl`. Do you see any medically impossible outliers?",
            "Encode `gender`, `smoker`, `county` and `insurance_type`.",
            "Train a Logistic Regression to predict `readmitted_30d` and report precision and recall.",
        ],
        advanced_exercises=[
            "The classes are imbalanced. Compare accuracy with recall and explain why accuracy misleads here.",
            "Try `class_weight='balanced'` and compare the confusion matrices.",
        ],
    ),
    "Agriculture": DomainTemplate(
        title="Smallholder Crop Yield",
        builder=gen.build_agriculture,
        id_column="farm_id",
        target="yield_kg_per_acre",
        task_type="regression",
        project="Predict crop yield per acre for smallholder farms",
        learning_objectives=[
            "Standardise inconsistent category spellings",
            "One-hot encode crop, soil and county features",
            "Fit and interpret a linear regression for crop yield (RMSE, R²)",
        ],
        description=(
            "An agricultural extension programme wants to predict crop yield per acre so "
            "it can target advice to the farms that need it most. Each row is a farm's "
            "season: crop, soil, weather, inputs and extension visits."
        ),
        exercises=[
            "Check missing values in `rainfall_mm` and `fertilizer_kg_per_acre`; impute them sensibly.",
            "Standardise the inconsistent spellings in `crop` and `soil_type`.",
            "Visualise yield by crop. Which crop has the highest median yield?",
            "One-hot encode `crop`, `soil_type` and `county`, then split 80/20.",
            "Fit a Linear Regression and report RMSE and R².",
        ],
        advanced_exercises=[
            "Compare Ridge and Lasso. Which features does Lasso shrink to zero?",
            "Is the effect of irrigation the same for every crop? Explore an interaction term.",
        ],
    ),
    "Finance": DomainTemplate(
        title="Microloan Default Prediction",
        builder=gen.build_finance,
        id_column="customer_id",
        target="defaulted",
        task_type="classification",
        project="Predict which microloan borrowers will default",
        learning_objectives=[
            "Treat extreme income outliers",
            "Engineer a loan-to-income ratio feature",
            "Distinguish ordinal from nominal encoding",
            "Predict loan default with logistic regression",
        ],
        description=(
            "A digital lender issues small loans through mobile money. It wants to predict "
            "which applicants will default. Each row is a past borrower with income, "
            "credit score and mobile-money activity."
        ),
        exercises=[
            "Explore `monthly_income_kes` - are there unrealistic outliers? How will you treat them?",
            "Create a new feature: `loan_to_income = loan_amount_kes / monthly_income_kes`.",
            "Label-encode `education_level` (it is ordinal!) and one-hot encode `employment_status`.",
            "Train a Logistic Regression to predict `defaulted`.",
            "Which three features most increase default risk? Use the model coefficients.",
        ],
        advanced_exercises=[
            "Scale features before Logistic Regression and explain why it matters.",
            "Choose a probability threshold that keeps the default rate of approved loans under 10%.",
        ],
    ),
    "Education": DomainTemplate(
        title="Student Performance Prediction",
        builder=gen.build_education,
        id_column="student_id",
        target="final_score",
        task_type="regression",
        project="Predict students' final exam scores",
        learning_objectives=[
            "Validate value ranges (attendance between 0 and 1)",
            "Map an ordinal variable to ordered numbers",
            "Diagnose overfitting by comparing train and test R²",
        ],
        description=(
            "A county education office wants to identify students at risk of low exam "
            "scores early in the year. Each row is a student with study habits, "
            "attendance, household background and previous score."
        ),
        exercises=[
            "Handle missing `study_hours_per_week` and `attendance_rate` values.",
            "Check `attendance_rate` - every value should be between 0 and 1. Fix any that are not.",
            "Map `parental_education` to numbers that respect its order.",
            "Fit a Linear Regression for `final_score`. Interpret the coefficient of `study_hours_per_week`.",
            "Compare train and test R². Is the model overfitting?",
        ],
        advanced_exercises=[
            "Convert `final_score` into pass/fail (>= 50) and build a classifier instead.",
            "Is there a gender gap in scores after controlling for other features?",
        ],
    ),
    "Monitoring & Evaluation": DomainTemplate(
        category=DEVELOPMENT,
        title="Livelihoods Programme Impact",
        builder=gen.build_mne,
        id_column="household_id",
        target="endline_monthly_income_kes",
        task_type="regression",
        project="Predict household income at endline and estimate programme impact",
        learning_objectives=[
            "Clean household survey data",
            "Compare outcomes between programme participants and non-participants",
            "Communicate an M&E finding to a non-technical manager",
        ],
        description=(
            "An NGO ran a livelihoods programme in arid and semi-arid counties. You have "
            "baseline and endline household survey data. Estimate how participation, "
            "training and credit access relate to endline income."
        ),
        exercises=[
            "Clean the survey: handle missing values and duplicate household records.",
            "Compute the average income change (endline - baseline) for participants vs non-participants.",
            "Plot `months_in_program` against income change. What pattern do you see?",
            "Fit a regression for `endline_monthly_income_kes` using baseline income and programme variables.",
            "Write a short M&E finding (3 sentences) a programme manager could understand.",
        ],
        advanced_exercises=[
            "Why is a simple participant vs non-participant comparison not proof of impact? Discuss selection bias.",
            "Disaggregate results by `head_gender` and `region`.",
        ],
    ),
    "Retail": DomainTemplate(
        title="Customer Churn Prediction",
        builder=gen.build_retail,
        id_column="customer_id",
        target="churned",
        task_type="classification",
        project="Predict which loyalty customers will churn",
        learning_objectives=[
            "Fix inconsistent categorical labels",
            "Decide whether outliers are errors or genuine extremes",
            "Build a churn classifier and read a confusion matrix",
        ],
        description=(
            "A supermarket chain wants to know which loyalty customers are about to stop "
            "shopping with them so it can send targeted offers. Each row is a customer "
            "with visit frequency, basket size, payment method and complaints."
        ),
        exercises=[
            "Fix the inconsistent labels in `preferred_payment` and `membership_tier`.",
            "Investigate outliers in `avg_basket_kes`. Are they errors or big spenders?",
            "Compare churn rates by `membership_tier` with a bar chart.",
            "Train a Logistic Regression to predict `churned` and show a confusion matrix.",
            "Recommend one business action based on your model.",
        ],
        advanced_exercises=[
            "Engineer an RFM-style feature (recency, frequency, monetary) and test if it helps.",
            "Plot the ROC curve and report AUC.",
        ],
    ),
}
