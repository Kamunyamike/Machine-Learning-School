"""Tests for notebook parsing, static checks and the review pipeline (AI mocked)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

from services import notebook_reviewer as nr
from services import static_analysis as sa


def make_nb(cells) -> bytes:
    nb = new_notebook()
    nb.cells = cells
    return nbformat.writes(nb).encode("utf-8")


def code(src, outputs=None, executed=True):
    cell = new_code_cell(src, outputs=outputs or [])
    cell.execution_count = 1 if executed else None
    return cell


GOOD_NB = make_nb([
    new_markdown_cell("# Loan Default Prediction\nGoal: predict which borrowers default. "
                      "We clean the data, explore it, and compare models." + " detail" * 120),
    code("import pandas as pd\nimport plotly.express as px\ndf = pd.read_csv('finance.csv')\ndf.info()",
         [new_output("stream", name="stdout", text="<class 'pandas.DataFrame'>\n")]),
    new_markdown_cell("## Cleaning\nWe impute missing values with the median and drop duplicates."),
    code("df = df.drop_duplicates()\nprint(df.isna().sum())\ndf['age'] = df['age'].fillna(df['age'].median())\n"
         "q1, q3 = df['monthly_income_kes'].quantile([.25, .75])\n"
         "df['gender'] = df['gender'].str.strip().str.title()"),
    code("px.box(df, y='monthly_income_kes')",
         [new_output("display_data", data={"image/png": "iVBOR", "text/plain": "<Figure>"})]),
    new_markdown_cell("## Modelling"),
    code("from sklearn.model_selection import train_test_split\n"
         "from sklearn.pipeline import Pipeline\nfrom sklearn.compose import ColumnTransformer\n"
         "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n"
         "from sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import classification_report\n"
         "X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)\n"
         "prep = ColumnTransformer([('num', StandardScaler(), num_cols), ('cat', OneHotEncoder(), cat_cols)])\n"
         "model = Pipeline([('prep', prep), ('clf', LogisticRegression())])\n"
         "model.fit(X_train, y_train)\nprint(classification_report(y_test, model.predict(X_test)))",
         [new_output("execute_result", data={"text/plain": "precision recall f1"}, execution_count=1)]),
    new_markdown_cell("## Conclusion\nCredit score and employment status matter most. Next steps: tune the threshold."),
])

POOR_NB = make_nb([
    code("import pandas as pd\ndf = pd.read_csv('x.csv')"),
    code("df.foo()", [new_output("error", ename="AttributeError", evalue="no foo", traceback=[])]),
    code("print(1)", executed=False),
])


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def test_parse_extracts_markdown_code_and_outputs():
    nb = nr.parse_notebook(GOOD_NB)
    assert len(nb.markdown_cells) == 4
    assert len(nb.code_cells) == 4
    outputs = [o for c in nb.code_cells for o in c.outputs]
    assert any("pandas.DataFrame" in o for o in outputs)
    assert any("precision" in o for o in outputs)
    assert "<Figure>" in outputs or "[image output]" in outputs


def test_parse_detects_errors_and_unexecuted_cells():
    stats = nr.parse_notebook(POOR_NB).stats()
    assert stats["cells_with_errors"] == 1
    assert stats["executed_code_cells"] == 2
    assert stats["markdown_cells"] == 0


@pytest.mark.parametrize("raw", [b"not json at all", b'{"cells": "nope"}', b"\xff\xfe\x00"])
def test_parse_rejects_invalid_files(raw):
    with pytest.raises(ValueError):
        nr.parse_notebook(raw)


def test_parse_rejects_empty_and_huge_notebooks():
    with pytest.raises(ValueError, match="no markdown or code"):
        nr.parse_notebook(make_nb([]))
    with pytest.raises(ValueError, match="5 MB"):
        nr.parse_notebook(b" " * (nr.MAX_UPLOAD_BYTES + 1))


# ---------------------------------------------------------------------------
# Static checks & heuristic rubric
# ---------------------------------------------------------------------------

def test_static_checks_on_good_notebook():
    checks = nr.static_checks(nr.parse_notebook(GOOD_NB))
    for flag in ["uses_pandas", "uses_sklearn", "inspects_data", "handles_missing",
                 "handles_duplicates", "handles_outliers", "cleans_categories", "encodes",
                 "scales", "splits_data", "trains_model", "evaluates_model", "uses_pipeline",
                 "visualizes", "has_conclusion"]:
        assert checks[flag], flag
    assert not checks["possible_leakage"]


def test_leakage_detection():
    leaky = nr.parse_notebook(make_nb([code(
        "X = StandardScaler().fit_transform(X)\nX_tr, X_te = train_test_split(X)")]))
    safe = nr.parse_notebook(make_nb([code(
        "X_tr, X_te = train_test_split(X)\nX_tr = StandardScaler().fit_transform(X_tr)")]))
    assert nr.static_checks(leaky)["possible_leakage"]
    assert not nr.static_checks(safe)["possible_leakage"]


def test_heuristic_scores_good_above_poor():
    good = nr.heuristic_rubric(nr.static_checks(nr.parse_notebook(GOOD_NB)))
    poor = nr.heuristic_rubric(nr.static_checks(nr.parse_notebook(POOR_NB)))
    assert set(good) == set(nr.RUBRIC_WEIGHTS)
    assert all(0 <= v <= 100 for v in {**good, **poor}.values())
    assert nr.weighted_score(good) > nr.weighted_score(poor) + 30


def test_weights_sum_to_100():
    assert sum(nr.RUBRIC_WEIGHTS.values()) == 100
    assert nr.weighted_score({k: 100 for k in nr.RUBRIC_WEIGHTS}) == 100
    assert nr.weighted_score({k: 0 for k in nr.RUBRIC_WEIGHTS}) == 0


def test_notebook_to_text_is_ordered_and_truncated():
    nb = nr.parse_notebook(GOOD_NB)
    text = nr.notebook_to_text(nb)
    assert text.index("MARKDOWN") < text.index("CODE")
    assert "[Output]" in text
    short = nr.notebook_to_text(nb, max_chars=500)
    assert "truncated" in short and len(short) < 700


# ---------------------------------------------------------------------------
# Review: offline
# ---------------------------------------------------------------------------

REPORT_KEYS = {"mode", "score", "rubric", "summary", "strengths", "weaknesses",
               "recommended_topics", "recommended_next_lesson", "checks"}


def test_offline_review_report_shape():
    report = nr.review_notebook(nr.parse_notebook(POOR_NB))
    assert REPORT_KEYS <= report.keys()
    assert report["mode"] == "offline"
    assert 0 <= report["score"] <= 100
    assert report["strengths"] and report["weaknesses"]
    assert any("error" in w for w in report["weaknesses"])
    assert report["recommended_next_lesson"]["id"] == "ml-02-01"  # first gap: missing values
    json.dumps(report)  # must be storable in SQLite


# ---------------------------------------------------------------------------
# Review: AI (mocked client)
# ---------------------------------------------------------------------------

class FakeClient:
    def __init__(self, payload=None, exc=None):
        self.payload, self.exc, self.calls = payload, exc, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        msg = SimpleNamespace(content=json.dumps(self.payload))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_ai_review_is_normalised(monkeypatch):
    payload = {
        "rubric": {"knowledge": 90, "coding": 150, "data_cleaning": "80", "modeling": None,
                   "documentation": 70, "visualization": 60},
        "summary": "Solid work.",
        "strengths": ["Good pipeline use", ""],
        "weaknesses": "Tune the threshold",
        "recommended_topics": ["ROC curves"],
        "recommended_next_lesson": "Logistic Regression for Classification",
    }
    fake = FakeClient(payload)
    monkeypatch.setattr(nr, "get_client", lambda: fake)
    report = nr.review_notebook(nr.parse_notebook(GOOD_NB))

    assert report["mode"] == "ai"
    assert report["rubric"]["coding"] == 100                 # clamped
    assert report["rubric"]["data_cleaning"] == 80           # coerced from string
    assert 0 <= report["rubric"]["modeling"] <= 100          # None → heuristic fallback
    assert report["strengths"] == ["Good pipeline use"]      # blanks dropped
    assert report["weaknesses"] == ["Tune the threshold"]    # str → list
    assert report["recommended_next_lesson"]["id"] == "ml-10-01"
    assert report["score"] == nr.weighted_score(report["rubric"])
    call = fake.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert "Loan Default Prediction" in call["messages"][1]["content"]


def test_ai_unknown_lesson_falls_back_to_suggestion(monkeypatch):
    fake = FakeClient({"rubric": {}, "recommended_next_lesson": "Quantum Basket Weaving"})
    monkeypatch.setattr(nr, "get_client", lambda: fake)
    report = nr.review_notebook(nr.parse_notebook(POOR_NB))
    assert report["recommended_next_lesson"] is not None


def test_ai_failure_falls_back_to_offline(monkeypatch):
    monkeypatch.setattr(nr, "get_client", lambda: FakeClient(exc=TimeoutError("slow")))
    report = nr.review_notebook(nr.parse_notebook(GOOD_NB))
    assert report["mode"] == "offline"
    assert "temporarily unavailable (Request timed out: OpenAI" in report["note"]
    assert report["ai_error"]["exc_type"] == "TimeoutError" and report["ai_error"]["retryable"]


def test_report_markdown():
    report = nr.review_notebook(nr.parse_notebook(GOOD_NB))
    md = nr.report_markdown("loan.ipynb", report, "Amina Otieno")
    assert f"Notebook Score: {report['score']}/100" in md
    assert "## Strengths" in md and "## Areas for Improvement" in md
    assert "| Data Cleaning |" in md and "Amina Otieno" in md


# ---------------------------------------------------------------------------
# Deterministic static analysis (runs before the LLM)
# ---------------------------------------------------------------------------

def test_analysis_structure_and_workflow():
    a = sa.analyze_notebook(nr.parse_notebook(GOOD_NB))
    assert a["structure"]["markdown_cells"] == 4 and a["structure"]["code_cells"] == 4
    assert a["documentation"]["has_title"] and a["documentation"]["has_conclusion"]
    w = a["workflow"]
    tts = w["train_test_split"]
    assert tts["detected"] and tts["stratified"] and not tts["random_state"] and tts["cells"] == [6]
    assert w["model_training"]["estimators"] == ["LogisticRegression"]
    assert w["model_training"]["fit_calls"] == 1
    assert w["evaluation"]["metrics"] == ["classification_report"]
    assert w["visualization"]["detected"] and w["visualization"]["plot_calls"] == 1
    assert "plotly" in w["visualization"]["libraries"]
    assert a["workflow_coverage"]["steps_detected"] == 12
    assert {"pandas", "sklearn", "plotly"} <= set(a["libraries"])
    json.dumps(a)  # stored in jsonb and embedded in the prompt


def test_comments_and_strings_are_not_detections():
    a = sa.analyze_notebook(nr.parse_notebook(make_nb([code(
        "# later: train_test_split and model.fit\n"
        "note = 'we will plot with plt.plot and use accuracy_score'\nx = 1")])))
    for step in ("train_test_split", "model_training", "visualization", "evaluation"):
        assert not a["workflow"][step]["detected"], step


def test_transformer_fit_is_not_model_training():
    a = sa.analyze_notebook(nr.parse_notebook(make_nb([code(
        "scaler = StandardScaler()\nX = scaler.fit_transform(X)\nenc = OneHotEncoder().fit(X)")])))
    assert not a["workflow"]["model_training"]["detected"]
    assert a["workflow"]["scaling"]["detected"] and a["workflow"]["encoding"]["detected"]


def test_magics_are_ignored_and_broken_cells_fall_back_to_regex():
    a = sa.analyze_notebook(nr.parse_notebook(make_nb([
        code("%matplotlib inline\n!pip install seaborn\nimport pandas as pd\ndf = pd.read_csv('x.csv')"),
        code("df.head(\nX_tr, X_te = train_test_split(X)"),   # syntax error
    ])))
    assert a["workflow"]["data_loading"]["detected"]
    assert a["risks"]["unparsed_cells"] == [1]
    assert a["workflow"]["train_test_split"]["detected"]  # found by the regex fallback


def test_leakage_detail_names_cells():
    a = sa.analyze_notebook(nr.parse_notebook(make_nb([
        code("scaler = StandardScaler()\nX = scaler.fit_transform(X)"),
        code("X_tr, X_te, y_tr, y_te = train_test_split(X, y)"),
    ])))
    assert a["risks"]["possible_leakage"]
    assert "cell 0" in a["risks"]["leakage_detail"] and "cell 1" in a["risks"]["leakage_detail"]


def test_static_analysis_json_is_in_llm_prompt(monkeypatch):
    fake = FakeClient({"rubric": {}})
    monkeypatch.setattr(nr, "get_client", lambda: fake)
    report = nr.review_notebook(nr.parse_notebook(GOOD_NB))
    prompt = fake.calls[0]["messages"][1]["content"]
    assert "STATIC ANALYSIS" in prompt
    block = prompt.split("```json", 1)[1].split("```", 1)[0]
    embedded = json.loads(block)
    assert embedded == report["analysis"]
    assert embedded["structure"]["code_cells"] == 4
    assert embedded["workflow"]["train_test_split"]["detected"] is True
    assert prompt.index("STATIC ANALYSIS") < prompt.index("NOTEBOOK CONTENT")


def test_report_markdown_includes_static_analysis():
    report = nr.review_notebook(nr.parse_notebook(POOR_NB))
    md = nr.report_markdown("x.ipynb", report, "Amina Otieno", "MLA-2026-0001")
    assert "## Static Analysis" in md and "MLA-2026-0001" in md and "Missing:" in md
