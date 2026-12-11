"""Decision Journal exports: code for each decision and a project report.

* code_for() / prepare_code(): the pandas and scikit-learn code for each decision,
  used by the publication-quality notebook (services/notebook_builder.py).
* to_report(): a Markdown project report: dataset summary, decision table,
  detailed log including revisions, reflection questions and open issues.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from services import decision_journal as dj

PIPELINE_ORDER = ["duplicates", "missing_values", "target", "encoding", "scaling", "model"]
MODEL_IMPORTS = {
    "Logistic Regression": ("sklearn.linear_model", "LogisticRegression", "max_iter=1000"),
    "Linear Regression": ("sklearn.linear_model", "LinearRegression", ""),
    "Ridge Regression": ("sklearn.linear_model", "Ridge", ""),
    "Decision Tree": ("sklearn.tree", "DecisionTree{task}", "random_state=42"),
    "Random Forest": ("sklearn.ensemble", "RandomForest{task}", "random_state=42"),
    "Gradient Boosting": ("sklearn.ensemble", "GradientBoosting{task}", "random_state=42"),
    "k-Nearest Neighbours": ("sklearn.neighbors", "KNeighbors{task}", ""),
    "Support Vector Machine": ("sklearn.svm", "SVC", ""),
}
SCALERS = {"StandardScaler": "StandardScaler", "MinMaxScaler": "MinMaxScaler", "RobustScaler": "RobustScaler"}
TRUE_VALUES = "['1', 'yes', 'true', 'y', 't']"


def _q(name: str) -> str:
    return name.replace("\\", "\\\\").replace("'", "\\'")


def _kind(profile: dict[str, Any], name: str) -> str:
    c = next((c for c in profile["column_profiles"] if c["name"] == name), None)
    return c["kind"] if c else ""


def _to_number(col: str) -> str:
    return f"pd.to_numeric(df['{col}'].astype(str).str.replace(',', ''), errors='coerce')"


# ---------------------------------------------------------------------------
# Code for each decision
# ---------------------------------------------------------------------------

def code_for(d: dict[str, Any], profile: dict[str, Any], task: str) -> str:
    """Python implementing one decision (variables: df before the split; X, y after the target)."""
    t, choice, col = d["decision_type"], d["choice"], _q(d.get("subject") or "")
    if t == "duplicates":
        ids = [c["name"] for c in profile["column_profiles"] if c["kind"] == "identifier"]
        if choice == "Drop exact duplicates":
            return "print('Rows before:', len(df))\ndf = df.drop_duplicates()\nprint('Rows after:', len(df))"
        if choice == "Drop duplicates by ID column" and ids:
            return (f"print('Rows before:', len(df))\ndf = df.drop_duplicates(subset=['{_q(ids[0])}'])\n"
                    "print('Rows after:', len(df))")
        return "print('Duplicate rows kept:', df.duplicated().sum())"
    if t == "missing_values":
        numeric = _kind(profile, d["subject"]) in ("numeric", "numeric_text")
        prep = f"df['{col}'] = {_to_number(col)}\n" if _kind(profile, d["subject"]) == "numeric_text" else ""
        note = "# For a final model, learn this value on the training set only (SimpleImputer in a Pipeline).\n"
        fill = {"Fill with the median": f"df['{col}'] = df['{col}'].fillna(df['{col}'].median())",
                "Fill with the mean": f"df['{col}'] = df['{col}'].fillna(df['{col}'].mean())",
                "Fill with the most frequent value": f"df['{col}'] = df['{col}'].fillna(df['{col}'].mode()[0])",
                "Fill with 'Unknown'": f"df['{col}'] = df['{col}'].fillna('Unknown')"}
        if choice in fill:
            return prep + note + fill[choice]
        if choice == "Add a missing indicator and fill":
            value = f"df['{col}'].median()" if numeric else "'Unknown'"
            return (prep + f"df['{col}_missing'] = df['{col}'].isna().astype(int)\n"
                    f"df['{col}'] = df['{col}'].fillna({value})")
        if choice == "Drop rows with missing values":
            return f"df = df.dropna(subset=['{col}'])\nprint('Rows left:', len(df))"
        if choice == "Drop the column":
            return f"df = df.drop(columns=['{col}'])"
        return f"print('{col}: missing values left as is:', df['{col}'].isna().sum())"
    if t == "target":
        target = _q(choice)
        prep = f"df['{target}'] = {_to_number(target)}\n" if _kind(profile, choice) == "numeric_text" else ""
        return (prep + f"df = df.dropna(subset=['{target}'])\ntarget = '{target}'\n"
                "y = df[target]\nX = df.drop(columns=[target])\n"
                + ("print(y.value_counts(normalize=True).round(3))" if task == "classification"
                   else "print(y.describe())"))
    if t == "encoding":
        code = {
            "One-hot encoding": f"X = pd.get_dummies(X, columns=['{col}'], drop_first=True, dtype=int)",
            "Ordinal encoding": (f"# Reorder this list into the categories' natural order before running.\n"
                                 f"order = sorted(X['{col}'].dropna().astype(str).str.strip().unique())\n"
                                 f"X['{col}'] = X['{col}'].astype(str).str.strip().map({{v: i for i, v in "
                                 f"enumerate(order)}})"),
            "Binary 0/1 mapping": (f"X['{col}'] = X['{col}'].astype(str).str.strip().str.lower()"
                                   f".isin({TRUE_VALUES}).astype(int)"),
            "Target encoding": (f"# Leakage warning: for a final model compute these means on training folds only.\n"
                                "y_num = y if pd.api.types.is_numeric_dtype(y) else "
                                "pd.Series(pd.factorize(y)[0], index=y.index)\n"
                                f"means = y_num.groupby(X['{col}']).mean()\n"
                                f"X['{col}'] = X['{col}'].map(means)"),
            "Frequency encoding": f"X['{col}'] = X['{col}'].map(X['{col}'].value_counts(normalize=True))",
            "Drop the column": f"X = X.drop(columns=['{col}'])",
        }
        # The column may have been dropped by an earlier missing-value decision.
        body = code[choice].replace("\n", "\n    ")
        return (f"if '{col}' in X.columns:\n    {body}\nelse:\n"
                f"    print('{col} was already dropped earlier; nothing to encode.')")
    if t == "scaling":
        if choice in SCALERS:
            return (f"from sklearn.preprocessing import {SCALERS[choice]}\n\n"
                    "num_cols = X_train.select_dtypes('number').columns\n"
                    f"scaler = {SCALERS[choice]}()\n"
                    "X_train[num_cols] = scaler.fit_transform(X_train[num_cols])  # fit on training data only\n"
                    "X_test[num_cols] = scaler.transform(X_test[num_cols])")
        if choice == "Log transform skewed columns":
            skewed = [c["name"] for c in profile["column_profiles"]
                      if abs((c.get("stats") or {}).get("skew") or 0) > 1]
            cols = ", ".join(f"'{_q(c)}'" for c in skewed)
            return (f"skewed = [c for c in [{cols}] if c in X_train.columns]\n"
                    "for c in skewed:\n"
                    "    X_train[c] = np.log1p(X_train[c].clip(lower=0))\n"
                    "    X_test[c] = np.log1p(X_test[c].clip(lower=0))\nprint('Log-transformed:', skewed)")
        return "# No scaling: features keep their original units."
    module, cls, args = MODEL_IMPORTS[choice]
    cls = cls.format(task="Classifier" if task == "classification" else "Regressor")
    if task == "classification":
        evaluation = ("from sklearn.dummy import DummyClassifier\nfrom sklearn.metrics import accuracy_score, "
                      "classification_report\n\n"
                      "baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)\n"
                      "print('Baseline accuracy:', round(accuracy_score(y_test, baseline.predict(X_test)), 3))\n"
                      "print('Model accuracy:   ', round(accuracy_score(y_test, pred), 3))\n"
                      "print(classification_report(y_test, pred, zero_division=0))")
    else:
        evaluation = ("from sklearn.dummy import DummyRegressor\nfrom sklearn.metrics import mean_absolute_error, "
                      "r2_score\n\n"
                      "baseline = DummyRegressor(strategy='median').fit(X_train, y_train)\n"
                      "print('Baseline MAE:', round(mean_absolute_error(y_test, baseline.predict(X_test)), 3))\n"
                      "print('Model MAE:   ', round(mean_absolute_error(y_test, pred), 3))\n"
                      "print('Model R2:    ', round(r2_score(y_test, pred), 3))")
    return (f"from {module} import {cls}\n\nmodel = {cls}({args})\nmodel.fit(X_train, y_train)\n"
            f"pred = model.predict(X_test)\n\n{evaluation}")


def prepare_code(profile: dict[str, Any], decisions: list[dict[str, Any]], task: str) -> str:
    """Automatic step between encoding and modelling so the notebook always runs end to end."""
    current = dj.latest(decisions)
    encoded = {s for (t, s) in current if t == "encoding"}
    drop = [c["name"] for c in profile["column_profiles"] if c["kind"] in ("identifier", "datetime", "text")]
    to_num = [c["name"] for c in profile["column_profiles"] if c["kind"] == "numeric_text"]
    strat = ", stratify=y" if task == "classification" else ""
    return (
        "from sklearn.model_selection import train_test_split\n\n"
        f"X = X.drop(columns=[c for c in {[_q(d) for d in drop]!r} if c in X.columns])\n"
        f"for c in [c for c in {[_q(t) for t in to_num]!r} if c in X.columns]:\n"
        "    X[c] = pd.to_numeric(X[c].astype(str).str.replace(',', ''), errors='coerce')\n"
        f"remaining = [c for c in X.select_dtypes(exclude='number').columns if c not in {sorted(encoded)!r}]\n"
        "X = pd.get_dummies(X, columns=remaining, drop_first=True, dtype=int)\n"
        "X = X.fillna(X.median(numeric_only=True))\n"
        f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42{strat})\n"
        "print('Train:', X_train.shape, ' Test:', X_test.shape)")


def _decision_markdown(n: int, d: dict[str, Any], decisions: list[dict[str, Any]]) -> str:
    spec = dj.DECISION_TYPES[d["decision_type"]]
    details = d.get("details") or {}
    a = details.get("assessment") or {}
    subject = f" (`{d['subject']}`)" if d.get("subject") else ""
    prev = dj.revisions(decisions, d)
    lines = [f"## Decision {n}: {spec.label}{subject}", "",
             f"**What I chose:** {d['choice']}  ", f"**Why:** {d['reason']}  ",
             f"**What happened after:** {details.get('measured') or ''}"
             + (f" My note: {d['outcome']}" if d.get("outcome") else "") + "  "]
    if a:
        lines.append(f"**Mentor assessment:** {dj.VERDICT_LABEL[a['verdict']]}: {a['why']}  ")
    if prev:
        lines.append(f"**Revised from:** {', '.join(prev)}  ")
    return "\n".join(lines)


def _reflection_markdown(current: dict[tuple[str, str], dict[str, Any]]) -> str:
    seen = []
    for (t, _), _d in current.items():
        if t not in seen:
            seen.append(t)
    lines = ["## Reflection", ""] + [f"- **{dj.DECISION_TYPES[t].label}:** {dj.DECISION_TYPES[t].reflection}"
                                     for t in seen]
    return "\n".join(lines + ["", "- Which decision would you change if you started again, and why?"])


def to_report(profile: dict[str, Any], decisions: list[dict[str, Any]],
              learner: dict[str, Any] | None = None) -> str:
    """Markdown project report built from the journal."""
    learner = learner or {}
    current = dj.latest(decisions)
    target = dj.current_target(decisions)
    ordered = sorted(current.values(), key=lambda d: PIPELINE_ORDER.index(d["decision_type"]))
    out = [f"# Project report: {profile['name']}", "",
           f"{learner.get('student_name', 'Learner')} ({learner.get('student_id', '')}), "
           f"{datetime.now(timezone.utc):%d %B %Y}", "",
           "## Dataset", "",
           f"{profile['rows']:,} rows and {profile['columns']} columns; {profile['missing_pct']}% of values "
           f"missing; {profile['duplicate_rows']:,} duplicate rows.",
           f"Target: **{target}** ({dj.task_for(profile, target)})." if target else "Target: not chosen yet.",
           "", "## Decisions", "", "| Step | Decision | Choice | Assessment |", "|---|---|---|---|"]
    for i, d in enumerate(ordered, start=1):
        a = (d.get("details") or {}).get("assessment") or {}
        subject = f" ({d['subject']})" if d.get("subject") else ""
        out.append(f"| {i} | {dj.DECISION_TYPES[d['decision_type']].label}{subject} | {d['choice']} | "
                   f"{dj.VERDICT_LABEL.get(a.get('verdict'), '')} |")
    out += ["", "## Decision log", ""]
    for i, d in enumerate(ordered, start=1):
        out += [_decision_markdown(i, d, decisions).replace("## Decision", "### Decision"), ""]
    issues = [d for d in ordered if ((d.get("details") or {}).get("assessment") or {}).get("verdict")
              in (dj.CONSIDER, dj.RISKY)]
    missing_types = [dj.DECISION_TYPES[t].label for t in dj.ORDER if t not in {k for k, _ in current}]
    no_outcome = [d for d in ordered if not d.get("outcome")]
    out += ["## Open issues", ""]
    out += [f"- {dj.recap_sentence(d).replace('Earlier you decided', 'I decided')}" for d in issues] or \
        ["- None: every current decision was assessed as appropriate."]
    if missing_types:
        out.append(f"- Decisions not made yet: {', '.join(missing_types)}.")
    if no_outcome:
        out.append(f"- {len(no_outcome)} decisions have no note on what happened after.")
    out += ["", _reflection_markdown(current).replace("## Reflection", "## Reflection questions"), ""]
    return "\n".join(out)
